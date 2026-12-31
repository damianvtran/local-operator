"""MCP connection manager: fast-startup gate, deferred tools, reconnect breaker.

Ports the established MCP manager semantics onto the official
``mcp`` Python SDK:

- A 250 ms startup gate (``asyncio.wait(timeout=0.25)``): servers that finish
  the gate contribute live tools; servers still pending WITH a tool-cache hit
  contribute deferred tools whose execute awaits the connection first;
  pending servers without a cache hit contribute nothing until a background
  continuation swaps them in via the ``on_tools_changed`` callback.
- Reconnect on transport close with backoff ``[0.5, 1, 2, 4]`` s and a
  half-open circuit breaker: more than 5 attempts in a sliding 30 s window
  pauses auto-reconnect, then ONE probe reconnect runs after a cool-down of
  60 s doubling to a 15 min cap until one succeeds (manual reconnect resets
  it at once). An epoch counter incremented on ``disconnect_all`` and
  ``reload`` prevents a late reconnect from resurrecting a dead connection.
- Server-initiated ``notifications/tools/list_changed`` refreshes that
  server's tools and fires the tools-changed callback.

SDK imports are lazy where feasible so config-only callers never pay for the
transport machinery.

NOTE (session integration): this module deliberately does NOT wire itself
into the harness session loop — the ExecCli stream owns that integration
(``discover_and_load_mcp_tools`` + ``set_on_tools_changed`` rebinding). This
package exports only the manager surface; consumers must drive lifecycle.
"""

from __future__ import annotations

import asyncio
import functools
import importlib.util
import logging
import os
import re
import shutil
import subprocess
import sys
from collections import deque
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Coroutine,
    Mapping,
    Sequence,
)
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, TypeVar
from urllib.parse import urlsplit

from local_operator.ansi import strip_control_sequences
from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    AgentToolUpdate,
    TextContent,
    ToolContext,
    ToolResult,
)
from local_operator.incidents import MCP_BREAKER_REASON_PREFIX
from local_operator.mcp.auth import (
    REFRESH_CONTENTION,
    REFRESH_REFUSAL_ENDPOINT,
    REFRESH_REFUSAL_INFLIGHT,
    REFRESH_REFUSAL_LOCK,
    REFRESH_REFUSAL_UNATTRIBUTED,
    REFRESH_REFUSAL_UNCONFIRMED,
    REFRESH_REFUSAL_UNREACHABLE,
    REFRESH_REFUSAL_UNSENT,
    GrantMarker,
    McpAuthChallengeError,
    McpAuthRequiredError,
    McpRefreshContendedError,
    McpRefreshUnconfirmedError,
)
from local_operator.mcp.config import (
    MCPHttpServerConfig,
    MCPServerConfig,
    MCPSseServerConfig,
    MCPStdioServerConfig,
    load_all_mcp_configs,
    load_mcp_server_filters,
    server_own_turn_only,
    server_suppressed,
    tool_enabled_by_config,
    validate_server_config,
)
from local_operator.mcp.connection_failure import (
    CONNECT_OBSERVATION,
    ConnectionFailure,
    ConnectObservation,
)
from local_operator.mcp.secret_refs import McpSecretRefError, resolve_config_secrets
from local_operator.mcp.tool_bridge import (
    DEFAULT_UI_VISIBILITY,
    McpUiResource,
    McpUiResourceError,
    SeenUrlLedger,
    SnapshotDiffLedger,
    build_agent_tool,
    capture_producer_scope,
    clean_outbound_args,
    create_mcp_tool_name,
    extract_tool_meta,
    format_mcp_result,
    is_retriable_connection_error,
    mcp_tool_name_prefix,
    mcp_validation_schema_hint,
    outbound_args_note,
    parse_mcp_ui_resource,
    validate_mcp_ui_uri,
)
from local_operator.mcp.tool_cache import McpToolCache, config_digest
from local_operator.mcp.virtual import (
    VirtualMcpServer,
    VirtualMcpServerConfig,
    resolve_virtual_servers,
)
from local_operator.optional import missing_extra_error
from local_operator.tools.result_normalize import (
    RESULT_NORMALIZATION_DEFAULT,
    RESULT_NORMALIZATION_MODES,
    RESULT_NORMALIZATION_PATH,
    RESULT_TEXT_RENDERING_DEFAULT,
    RESULT_TEXT_RENDERING_PATH,
    SEARCH_SNIPPET_CHARS_DEFAULT,
    SEARCH_SNIPPET_CHARS_MAX,
    SEARCH_SNIPPET_CHARS_PATH,
    is_search_tool,
)

if TYPE_CHECKING:
    # Annotation-only SDK references: the extra may be absent, and even when
    # it is installed the real imports stay at their call sites so config-only
    # callers never pay for the transport machinery.
    from mcp.client.auth import OAuthClientProvider
    from mcp.client.session import IncomingMessage
    from mcp.client.streamable_http import TransportStreams
    from mcp.types import CallToolResult, ListToolsResult, PaginatedRequestParams, Tool

    from local_operator.mcp.auth import ManagedAuthStore
    from local_operator.network.credentials.mcp_bearer import BrokeredBearerAuth
    from local_operator.plugins.store import PluginStore
    from local_operator.remote_compute.custody_bearer import CustodyBearerAuth

logger = logging.getLogger(__name__)

# Result of one tool call raced against an abort; ``_race_abort`` is
# transparent to whatever the call itself resolves to.
_RaceT = TypeVar("_RaceT")


def _sdk_available() -> bool:
    """Whether the MCP client SDK is importable.

    The SDK is an optional extra: it drags in a TLS stack, a JSON Schema
    validator, and (on Windows) the pywin32 bundle, none of which the core
    agent needs. Probing with :func:`importlib.util.find_spec` avoids paying
    the import cost just to answer the question — the real imports stay at
    their call sites.
    """
    return importlib.util.find_spec("mcp") is not None


#: What every configured server's error says when the SDK is absent. A module
#: constant, not an inline string, because the session layer collapses these N
#: identical entries back into ONE report and compares against this exact value
#: rather than sniffing the text — the alternative is a substring match that goes
#: quietly wrong the day the wording changes.
MCP_SDK_MISSING_ERROR = missing_extra_error("mcp", "Connecting to MCP servers")

#: Fallback for a refusal code this build does not know (a newer peer writes a
#: code we cannot name), and the honest wording for our OWN failures that cannot
#: be attributed to a server answer at all (``REFRESH_REFUSAL_UNATTRIBUTED``).
#: Deliberately says only what is true of every refusal in the set — never
#: ``str(exc)``, whose URL prefix would render as the fragment this whole mapping
#: exists to remove. Defined ABOVE the table so the table can reference it rather
#: than repeat the sentence.
REFRESH_REFUSAL_UNKNOWN_TEXT = "the refresh did not complete"

#: Short, user-visible text per TRANSIENT refresh refusal, keyed by the stable
#: reason code the auth layer carries on the exception
#: (:data:`~local_operator.mcp.auth.REFRESH_REFUSAL_LOCK` and friends). Composed
#: HERE rather than in ``auth.py`` because the code, not the sentence, is what
#: travels: the auth layer's own ``str(exc)`` opens with
#: ``MCP OAuth token refresh for https://<host>/<path>`` and is ~55 cells before
#: it says anything distinguishing, so it cannot be the rendered copy.
#:
#: Every entry is measured against the two surfaces that clamp it — the startup
#: toast, whose detail line is ``failed: <name> — <this>`` truncated to 58 cells
#: at 100 columns and 36 at 44 (so <this> gets 41 and 19 respectively) — and the
#: durable notice, which is the full terminal width. The rules the wording obeys:
#:
#: * NO full URL and no subsystem internals (no "refresh lock", no "rotation"):
#:   the host line already names the server, and a user cannot act on our nouns;
#: * the DISTINGUISHING word comes first, because the toast tail-truncates: every
#:   entry must differ within its first ~19 cells or the 44-column card renders
#:   the same fragment for all of them (design review D1);
#: * the condition, not a promise: the two in-flight refusals read as states that
#:   may clear on their own (another session is on it; the exchange is still
#:   running), the other two name the server side as the problem, which is the
#:   only "does this heal by itself?" signal a user can get;
#: * NEVER blame a server for a request that did not go out. The two LOCAL
#:   shapes — nothing in the row the exchange could present, and a failure of
#:   our own coordination — get their own wording, because the endpoint code's
#:   "the server returned no token" is false about the wire AND about the
#:   server for both (review round 3, M2);
#: * NO command and NO "retrying": for a transient refusal the remedy
#:   mid-session is the manager's own backoff reconnect, while the startup gate
#:   schedules nothing at all — so offering a command would send the user at a
#:   destructive ``reauth`` for a self-healing condition, and promising a retry
#:   would be untrue at boot. Only the auth requirement
#:   (``McpRefreshUnconfirmedError``) leads with a command, and it is rendered by
#:   ``_auth_required_text``, not from this table.
#:
#: ``REFRESH_REFUSAL_UNATTRIBUTED`` shares :data:`REFRESH_REFUSAL_UNKNOWN_TEXT`
#: rather than minting a near-synonym: both mean "we cannot name a cause", and
#: two sentences for one honest statement would only invite them to drift.
_REFRESH_REFUSAL_TEXT: dict[str, str] = {
    REFRESH_REFUSAL_LOCK: "another session is refreshing",
    REFRESH_REFUSAL_INFLIGHT: "refresh still in progress",
    REFRESH_REFUSAL_ENDPOINT: "the server returned no token",
    REFRESH_REFUSAL_UNREACHABLE: "cannot reach the server",
    REFRESH_REFUSAL_UNSENT: "no stored token to send",
    REFRESH_REFUSAL_UNATTRIBUTED: REFRESH_REFUSAL_UNKNOWN_TEXT,
}

# ---------------------------------------------------------------------------
# Transport (network) failures
# ---------------------------------------------------------------------------
#
# Why this family is named at all: every other failure the connect path can
# produce is about ONE server — a grant needs a login, a stdio command is
# missing, a config does not validate — but a network fault takes out every
# remote server at once, and it is the only cause the user can act on at the
# moment they read it (tether, wait, change network). Reported as the SDK's own
# sentence (``Request 'initialize' timed out``) it read as an MCP fault: on the
# captured boot that produced this change, 10 of 11 servers "failed" with that
# line and nothing on screen said the machine's connection was the problem, so
# the fault was chased through MCP config and OAuth state instead. This copy is
# what the operator asked for — the word ``network`` is the signal — and it
# names the LAYER that failed rather than the culprit, so it stays true for a
# server-side outage as well as a dead link.
NETWORK_FAILURE_MARKER = "network: "

#: Detail token -> the phrase appended to :data:`NETWORK_FAILURE_MARKER`.
#: ``{host}`` is the server's host, substituted by :func:`_transport_failure`.
#: Every phrase states what the exchange did, never who was at fault.
_TRANSPORT_DETAIL_TEXT: dict[str, str] = {
    "unreachable": "cannot reach {host}",
    "timeout": "no response from {host} (timed out)",
    "dns": "cannot resolve {host}",
    "tls": "TLS handshake with {host} failed",
    "closed": "the connection to {host} closed",
}

#: Detail token -> the line for a transport failure with NO host to name (a
#: stdio child whose stream pumps died during the handshake). The CAUSE leads
#: and the classifier's internal token never appears, because this row is
#: clamped hard: ``failed: local — `` is already 16 cells of a 24-cell card, so
#: the old trailing parenthetical was the first thing every clamp ate —
#: measured on the single-failure line at 58/44/24 cells: ``… the transport
#: failed before the server an…`` / ``… the transport failed before…`` /
#: ``… the tra…``, i.e. the one informative word (``closed``) was the part
#: always lost (agent review R1-3).
_HOSTLESS_DETAIL_TEXT: dict[str, str] = {
    "unreachable": "transport failed before the server answered",
    "timeout": "transport timed out before the server answered",
    "dns": "transport could not resolve the server",
    "tls": "the TLS handshake failed before the server answered",
    "closed": "transport closed before the server answered",
}

#: Exception class name (matched anywhere in the MRO, see
#: :func:`_transport_failure`) -> detail token. Matched by NAME rather than by
#: ``isinstance`` for two reasons: this module imports neither httpx nor anyio
#: nor the mcp package to answer the question (it keeps its lazy-SDK property),
#: and an exception the SDK starts wrapping one layer deeper still classifies
#: through its base. The unit tests build the REAL exception types and assert
#: they classify, so an upstream rename fails a test instead of silently
#: unlabelling the network.
_TRANSPORT_EXC_DETAIL: dict[str, str] = {
    # httpx, which is what the SDK's transports raise from.
    "ConnectError": "unreachable",
    "ConnectTimeout": "timeout",
    "ReadTimeout": "timeout",
    "WriteTimeout": "timeout",
    "PoolTimeout": "timeout",
    "ReadError": "closed",
    "WriteError": "closed",
    "RemoteProtocolError": "closed",
    # anyio, one layer under httpx and under the stdio stream pumps.
    "BrokenResourceError": "closed",
    "ClosedResourceError": "closed",
    "EndOfStream": "closed",
    # socket/ssl/os, which reach us unwrapped when the SDK does not catch them.
    "ConnectionRefusedError": "unreachable",
    "ConnectionResetError": "closed",
    "ConnectionAbortedError": "closed",
    "BrokenPipeError": "closed",
    "gaierror": "dns",
    "SSLError": "tls",
    "SSLCertificateError": "tls",
    "CertificateError": "tls",
    "TimeoutError": "timeout",
}

#: An unresolved host hides INSIDE ``httpx.ConnectError`` as well as arriving on
#: its own (``socket.gaierror``): httpx wraps whatever the connector raised. The
#: cause chain is what tells the two apart, and "cannot resolve" is the detail
#: that points at the DNS layer rather than at the server, so it is worth the
#: extra walk. Both signals are checked because the wrapper is not always
#: faithful: the CLASS name catches the bare ``gaierror``, and the TEXT catches
#: the case where something upstream re-raised it as a plain ``OSError`` (httpx
#: carries the resolver's own sentence in the ConnectError message — measured:
#: ``ConnectError('[Errno 8] nodename nor servname provided, or not known')``).
#: The markers are resolver-specific enough that a false positive would still be
#: a network failure — only the phrase would be the wrong one.
_DNS_EXC_NAMES = frozenset({"gaierror"})
_DNS_TEXT_MARKERS = (
    "name or service not known",
    "nodename nor servname",
    "temporary failure in name resolution",
    "getaddrinfo failed",
)

#: JSON-RPC codes the MCP CLIENT's own dispatcher mints when the transport
#: failed under a request, as opposed to a server that answered with an
#: application error: ``-32000`` is ``CONNECTION_CLOSED`` and ``-32001`` is
#: ``REQUEST_TIMEOUT`` (``mcp.shared.jsonrpc_dispatcher``, where the pair is
#: documented as the client's own contract). Written as literals rather than
#: imported because those names are SDK internals — a rename there must not
#: turn this classifier into a silent no-op, so
#: ``test_mcp_transport_failure.py`` pins both numbers against the installed
#: SDK and fails if they move.
_TRANSPORT_RPC_DETAIL: dict[int, str] = {-32000: "closed", -32001: "timeout"}

#: The dispatcher's OWN wording for those codes, as (prefix, suffix) bounds:
#: ``CONNECTION_CLOSED`` is raised with the literal ``"Connection closed"``
#: and ``REQUEST_TIMEOUT`` interpolates the method name the caller asked for
#: (``Request 'initialize' timed out``). Matched as bounds rather than by
#: equality because the method is the caller's, not ours.
#:
#: WHY the code alone is not enough: both numbers sit in JSON-RPC's
#: implementation-defined SERVER range, and the SDK raises the SAME
#: ``MCPError`` class for a peer's own error response
#: (``mcp/shared/jsonrpc_dispatcher.py`` re-raises ``ErrorData`` verbatim). A
#: server answering ``-32000`` with "Internal error" therefore used to render
#: as "the connection to <host> closed" AND be counted against the user's
#: network — the mirror of the defect this change fixes, with several such
#: servers making the toast claim ``failed (network)`` over a perfectly good
#: link (agent review R1-1). Reading the pair together keeps the code match for
#: the client's own contract and refuses the peer's reuse of the number.
_TRANSPORT_RPC_MESSAGE: dict[int, tuple[str, str]] = {
    -32000: ("Connection closed", "Connection closed"),
    -32001: ("Request '", "' timed out"),
}


def _dispatcher_transport_detail(candidate: BaseException) -> str | None:
    """The transport detail for the CLIENT dispatcher's own error, or ``None``.

    Both halves are required — see :data:`_TRANSPORT_RPC_MESSAGE`. The shape
    test reads ``message``, which is the SDK's own property over the error
    payload, so a peer's ``ErrorData`` carrying that exact sentence is still an
    indistinguishable-from-ours case rather than a silent mislabel.
    """
    code = getattr(candidate, "code", None)
    if not isinstance(code, int) or isinstance(code, bool):
        return None
    detail = _TRANSPORT_RPC_DETAIL.get(code)
    if detail is None:
        return None
    bounds = _TRANSPORT_RPC_MESSAGE[code]
    message = getattr(candidate, "message", None)
    if not isinstance(message, str):
        return None
    prefix, suffix = bounds
    if not (message.startswith(prefix) and message.endswith(suffix)):
        return None
    return detail


def _host_of(url: str | None) -> str | None:
    """The host a user would recognise for ``url``, or ``None``.

    ``None`` for a stdio server (no URL at all) and for a URL with no host: the
    caller needs to know whether there is a host to NAME, which is what decides
    whether a failure may be called a network failure at all.
    """
    if not isinstance(url, str) or not url:
        return None
    host = urlsplit(url).netloc
    return host or None


def _transport_detail(exc: BaseException) -> str | None:
    """The transport detail token for ``exc``, or ``None`` if it is not one.

    Walks three shapes, in this order:

    * an anyio/``ExceptionGroup`` around the real failure, unwrapped to its
      leaves — the streamable-HTTP transport runs inside a task group, so this
      is the SHAPE a transport failure most often arrives in;
    * an ``MCPError`` carrying one of the client dispatcher's transport codes
      (:data:`_TRANSPORT_RPC_DETAIL`) IN the dispatcher's own wording
      (:data:`_TRANSPORT_RPC_MESSAGE`), which is how a request that died on a
      live-but-breaking transport surfaces ("Connection closed",
      "Request 'initialize' timed out");
    * anything in :data:`_TRANSPORT_EXC_DETAIL` by MRO name, with the cause
      chain consulted to split a wrapped DNS failure out of a plain
      ``ConnectError``.
    """
    for candidate in _exception_leaves(exc):
        detail = _dispatcher_transport_detail(candidate)
        if detail is not None:
            return detail
        for klass in type(candidate).__mro__:
            detail = _TRANSPORT_EXC_DETAIL.get(klass.__name__)
            if detail is None:
                continue
            if detail == "unreachable" and _chain_holds_dns(candidate):
                return "dns"
            return detail
    return None


def _exception_leaves(exc: BaseException) -> list[BaseException]:
    """``exc`` and every leaf nested inside it, groups flattened depth-first.

    One helper for both classifiers rather than two walks that could disagree
    about nesting: the SDK nests a transport group inside the session group, so
    the failure that matters can be two levels down.
    """
    leaves: list[BaseException] = []
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if isinstance(current, BaseExceptionGroup):
            stack.extend(current.exceptions)
            continue
        leaves.append(current)
    return leaves


def _chain_holds_dns(exc: BaseException) -> bool:
    """Whether a DNS failure appears in ``exc``'s CAUSE chain.

    Class name first (:data:`_DNS_EXC_NAMES`), then the message
    (:data:`_DNS_TEXT_MARKERS`) — see that constant for why one signal is not
    enough.

    ``__cause__`` only, deliberately: ``__context__`` is the IMPLICIT link
    (whatever was being handled when this exception was raised), not the
    exception that caused this one, so walking it lets an unrelated earlier
    resolver error in the same task relabel an ``unreachable`` as ``dns`` — and
    both are network failures, so only the phrase would be wrong (agent review
    R1-6).

    The DNS reading does not depend on that hop, measured on this tree against
    the real exception types:

    * a bare ``socket.gaierror`` is classified ``dns`` by
      :data:`_TRANSPORT_EXC_DETAIL`'s MRO match before any walk happens — the
      direct case is classification, not luck;
    * ``ConnectError`` whose ``__cause__`` is the ``gaierror`` reaches it
      through this walk;
    * a ``ConnectError``'s own *sentence* is the third net, and it is the one
      httpx's real chain needs: it nests ``ConnectError('[Errno 8] nodename nor
      servname provided, or not known')`` → ``ConnectError(gaierror(...))`` →
      ``gaierror`` with the last hop on ``__context__`` (confirmed by the
      round-2 reviewer's live probe), so the outermost sentence matching
      :data:`_DNS_TEXT_MARKERS` is what fires.

    What is left uncovered is a mapped wrapper whose only resolver evidence is a
    ``__context__`` hop AND whose sentence carries no marker: that reads
    ``unreachable`` instead of ``dns``. Both are network failures, and the
    alternative is the unsound hop above, so it is a recorded limit rather than
    a gap to close.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ in _DNS_EXC_NAMES:
            return True
        if any(marker in str(current).lower() for marker in _DNS_TEXT_MARKERS):
            return True
        if any(klass.__name__ in _DNS_EXC_NAMES for klass in type(current).__mro__):
            return True
        current = current.__cause__
    return False


def _transport_failure(exc: BaseException, url: str | None = None) -> tuple[str, str | None] | None:
    """``(detail, url)`` for a transport failure, or ``None``.

    The URL is carried alongside the detail because it is what decides whether
    the failure may be called a NETWORK failure at all: a stdio server has no
    host to name, so a failure in its stream pumps is still reported (a silent
    server is the defect this whole path exists to fix) but must never be
    counted as the user's connectivity being down.

    ``url`` is the CALLER's knowledge — the server's configured endpoint, read
    by :meth:`McpManager._server_url`. It has to be threaded in rather than
    taken from the exception, because the exceptions this classifier exists to
    name carry no URL at all: ``httpx.ConnectError``, ``socket.gaierror``,
    ``ssl.SSLError`` and anyio's resource errors all arrive bare, so without it
    a refused connection or a DNS failure could only ever render the hostless
    fallback. A URL the EXCEPTION holds wins when both are known (it is the one
    the failing exchange actually used); the passed one fills the gap.
    """
    leaves = _exception_leaves(exc)
    for candidate in leaves:
        if isinstance(candidate, McpTransportError):
            return candidate.detail, candidate.url or url
    detail = _transport_detail(exc)
    if detail is None:
        return None
    found_url: str | None = None
    for candidate in leaves:
        candidate_url = getattr(candidate, "url", None)
        if isinstance(candidate_url, str) and candidate_url:
            found_url = candidate_url
            break
    return detail, found_url or url


def _is_network_failure(exc: BaseException, url: str | None = None) -> bool:
    """Whether ``exc`` is a transport failure WITH a host to name."""
    found = _transport_failure(exc, url)
    return found is not None and _host_of(found[1]) is not None


def _observe_http_errors(
    leaves: list[BaseException], observation: ConnectObservation, url: str
) -> None:
    # Like _TRANSPORT_EXC_DETAIL, work across SDK versions without importing
    # either client's transport stack. httpx2 has a separate exception tree.
    for error in leaves:
        for cls in type(error).__mro__:
            if cls.__module__.partition(".")[0] not in ("httpx", "httpx2"):
                continue
            if cls.__name__ in (
                "LocalProtocolError",
                "PoolTimeout",
                "InvalidURL",
                "UnsupportedProtocol",
            ):
                observation.local_failure = True
            elif cls.__name__ == "HTTPStatusError" and observation.endpoint_status is None:
                # The hook already covers followed redirects. A status found
                # only on an exception still has to belong to this MCP dial.
                request = getattr(error, "request", None)
                key = _AuthChallengeWatcher._endpoint_key
                if (
                    request is not None
                    and observation.tracks(request)
                    and key(str(request.url)) == key(url)
                ):
                    response = getattr(error, "response", None)
                    observation.endpoint_status = getattr(response, "status_code", None)


def _connection_failure(
    exc: Exception, observation: ConnectObservation, url: str | None
) -> ConnectionFailure | None:
    """Classify a failed *remote* dial, not the prose rendered for the TUI."""
    if not url:
        return None
    leaves = _exception_leaves(exc)
    for error in leaves:
        if isinstance(error, (McpRefreshUnconfirmedError, McpRefreshContendedError)):
            if error.reason_code in (
                REFRESH_REFUSAL_ENDPOINT,
                REFRESH_REFUSAL_UNREACHABLE,
                REFRESH_REFUSAL_UNCONFIRMED,
            ):
                return observation.refresh
            return None
        if isinstance(error, (McpAuthRequiredError, McpAuthChallengeError)):
            return observation.recovery if observation.endpoint_status == 401 else None
    _observe_http_errors(leaves, observation, url)
    if observation.local_failure:
        return None
    # Streamable HTTP often hands us only an SDK error or cancellation. The
    # dedicated endpoint hooks still saw the actual response. A 4xx outside
    # the allowlist is NOT a network failure, even if the stream then closed.
    status = observation.endpoint_status
    if isinstance(status, int) and status >= 400:
        return ConnectionFailure.from_http(status)
    return ConnectionFailure("network") if _is_network_failure(exc, url) else None


def _transport_failure_text(exc: BaseException, url: str | None = None) -> str | None:
    """The ``network: …`` line for a transport failure, or ``None``.

    ``None`` means "not a transport failure", and every caller treats it as
    "fall through to the next classifier" — never as an empty message.
    ``url`` is the server's configured endpoint when the caller knows it; see
    :func:`_transport_failure` for why it cannot come from the exception.
    """
    found = _transport_failure(exc, url)
    if found is None:
        return None
    detail, url = found
    host = _host_of(url)
    if host is None:
        # No host to name (a stdio child), so this is NOT called a network
        # failure: the user's connection is not implicated, and saying so would
        # send them to diagnose a link that is fine.
        return _HOSTLESS_DETAIL_TEXT.get(detail, _HOSTLESS_DETAIL_TEXT["unreachable"])
    phrase = _TRANSPORT_DETAIL_TEXT.get(detail, _TRANSPORT_DETAIL_TEXT["unreachable"])
    return NETWORK_FAILURE_MARKER + phrase.format(host=host)


# Fast-startup gate: how long discovery blocks before deferring slow servers.
STARTUP_GATE_MS = 250

# Reconnect policy: escalating backoff, sliding-window circuit breaker.
RECONNECT_BACKOFF_S = (0.5, 1.0, 2.0, 4.0)
RECONNECT_BURST_WINDOW_S = 30.0
RECONNECT_BURST_LIMIT = 5

# Half-open breaker: once the burst limit trips, the fast ladder above stays
# paused and ONE probe reconnect runs after a cool-down of
# RECONNECT_PROBE_COOLDOWN_S, doubling per failed probe up to
# RECONNECT_PROBE_COOLDOWN_MAX_S (60 -> 120 -> 240 -> 480 -> 900 s), until one
# succeeds and closes the breaker.
#
# Why a probe at all: the breaker used to be OPEN for good. Nothing lifted it
# but the app's Reconnect, ``/mcp login`` or removing the server, so in an
# unattended runtime an outage that outlasted the ladder's five attempts
# (0.5+1+2+4+4 = 11.5 s of backoff) killed the server for the life of the
# process. Measured 2026-11-06: a runtime lost Slack at ~10:35 and answered
# "MCP server 'slack' is not connected" to every call and monitor tick for 3+
# hours, while sibling sessions on the same token read and posted to Slack.
#
# Why these numbers: the breaker exists so a flapping server is not hammered
# (5 attempts in 30 s), and the probe must not rebuild that load. A minute is
# twice the burst window, so even the first probe stands well clear of the
# burst that tripped, and it matches AUTH_REVALIDATE_INTERVAL_S, the other
# unattended heal.
# Doubling makes a server that is truly gone cost four probes in its first 15
# minutes and four an hour at the cap, each one connect and one log line. The
# 15 minute cap bounds how long a server that came back stays dark, which keeps
# a monitor watching it far inside its 24 h unavailable bound.
RECONNECT_PROBE_COOLDOWN_S = 60.0
RECONNECT_PROBE_COOLDOWN_MAX_S = 900.0

# How often a session re-reads the SHARED credential store for servers it gave
# up on over an auth failure (see :meth:`McpManager.revalidate_auth_blocked`).
#
# Why a poll at all: ``~/.local-operator/auth.db`` is shared by every running
# process, but nothing propagated a peer's re-auth INTO a process that had
# already blocked the server, so completing ``/mcp reauth`` in one session left
# every other running session dead for its whole lifetime (measured: two
# sessions booted at 08:52/08:56 still reported ``notion [disconnected]`` at
# 13:30 against a grant re-authed at 12:31 with 8h of life left).
#
# Why 60 s: the thing being waited on is a HUMAN completing a browser login, so
# a minute of latency is imperceptible against it, and the poll reads only
# auth-blocked servers — a healthy fleet pays zero SQLite reads. Measured at the
# operator's real row count (16 ``mcp-oauth`` rows, 36 total): 78.8 us per
# blocked server per tick, over TWO ``list_credentials`` calls — the storage
# constructor snapshots ``updated_at`` and ``grant_marker`` reads the row once.
# That puts the worst case (every server blocked, nine processes) at ~0.14 ms/s
# fleet-wide. Exported so tests can shrink it without patching a private name.
AUTH_REVALIDATE_INTERVAL_S = 60.0


class _NotRecorded:
    """The type of :data:`_MARKER_NOT_RECORDED` — "this caller cannot say".

    A real type rather than ``Any``, and that is the whole point of it existing:
    with the sentinel annotated ``Any``, a call site added later that forgets the
    ``is`` check type-checks silently, so the one mechanism that would flag it is
    disabled (agent review round 2, minor-1).
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover — diagnostics only
        return "_MARKER_NOT_RECORDED"


#: "This caller cannot say what grant it tried", as distinct from ``None``,
#: which is the real and different fact "the attempt read the store and the
#: store was unreadable". Collapsing the two made an unreadable pre-attempt
#: read fall back to a read AFTER the failed connect — reintroducing, for
#: exactly that case, the unfalsifiable block this module now exists to
#: prevent (agent review round 1, minor-1). Unknown-to-the-caller and
#: unknown-to-the-store are both "unknown" in English and must not be one
#: value in code.
_MARKER_NOT_RECORDED: _NotRecorded = _NotRecorded()


def _grant_change_is_evidence(marker: GrantMarker, known: GrantMarker) -> bool:
    """Whether a freshly read marker justifies spending one connect attempt.

    The single place the RETRY RULE lives, for the same reason
    :func:`~local_operator.mcp.auth._chain_stamp_of` is the single place its read
    rule lives: two copies of a rule that decides whether to spend a rotating
    refresh token is how one of them ends up able to storm.

    Two axes, and either one moving is evidence:

    * the STAMP — the row's chain stamp, which moves when a grant is actually
      replaced (a peer's ``/mcp reauth``, a login, a logout) — together with the
      row's TOMBSTONE, which the pre-witness rule (``marker == known``) compared
      as part of the same tuple and which is kept here for that reason: a peer
      tombstoning the grant we blocked on is news about it, and the one attempt
      it buys is bounded by the marker moving again. (Inert today, because the
      store strips ``grant_dead_at`` on write — the deferred tombstone finding —
      but the rule must not lose the axis the strip's fix will need.)
    * the WITNESS — ``grant_ok.at``, which moves when some process's connect
      STOOD UP on this chain. It is the only axis that can see a sibling's heal
      on the SAME chain, which a chain rule cannot: a sibling's rotation carries
      the stamp forward, so a session blocked during a temporary provider
      rejection would otherwise wait for a new grant that nobody is going to
      obtain.

    ``known.witness_at is None`` means this session has never consumed a witness,
    so ANY witness is news for it; otherwise the comparison is strictly NEWER,
    which is what makes an already-consumed value buy nothing. That strictness is
    the whole bound: a witness value exists only because a connect succeeded, and
    a success clears its own session's block, so retries are bounded by events
    rather than by ticks (measured: 6 witness values → 6 retries over 60 polls,
    never 60).

    An unreadable store never reaches here: both callers screen ``None`` out
    before this rule, because ``None`` is no information at all rather than a
    value that differs from whatever we hold.
    """
    if marker.stamp != known.stamp or marker.is_dead != known.is_dead:
        return True
    if marker.witness_at is None:
        return False
    return known.witness_at is None or marker.witness_at > known.witness_at


class _AttemptRecord:
    """One connect ATTEMPT's own record of the grant it started with.

    Created by the caller that can block on auth, filled by ``_connect_server``
    as its first act, and consumed by the single arm that blocks. Ownership is
    the fix, not a tidiness: the per-server dict this replaced could outlive the
    attempt it described, because ``_connect_server`` runs for callers that
    never block (``connect_configured_server``, and every non-auth failure), so a
    LATER auth failure that died before the seam popped a marker from an
    unrelated, older attempt and blocked against it (agent review round 2,
    major-2). A local record cannot do that by construction: nothing is keyed by
    server name, an unconsumed record is collected with the attempt's frame, and
    a caller that passes nothing records nothing.

    ``marker`` starts as "not recorded" rather than ``None`` so that a connect
    failing BEFORE it could read the store stays distinguishable from one that
    read the store and found it unreadable — see :data:`_MARKER_NOT_RECORDED`.

    The marker's third element (:class:`~local_operator.mcp.auth.GrantMarker`'s
    ``witness_at``) is the SUCCESS-WITNESS BASELINE, and it rides in the same
    value on purpose rather than in a field of its own: the baseline IS "the
    witness value this attempt read", which is exactly what the seam's single
    ``_grant_marker`` fetch already returns, so a second slot would be a second
    copy of one fact — the class of duplicated state this module keeps paying
    for. What matters is that it is taken BY THE ATTEMPT (at the seam, before the
    transport opens) and not at block time: a witness written during our failing
    attempt is one this session has NOT consumed, so a baseline read afterwards
    would swallow it and the block would never lift (the same defect class as the
    round-2 major-2 marker, on the witness axis).
    """

    __slots__ = ("marker",)

    def __init__(self) -> None:
        self.marker: GrantMarker | None | _NotRecorded = _MARKER_NOT_RECORDED


# Reconnect attempts are accounted in one sliding window per server
# (``_reconnect_history``); the backoff ladder position is separate state
# (``_backoff_index``) so a successful reconnect resets the LADDER but never
# clears the window — a flapping server still trips the breaker (MCP-07).
# The window IS cleared when the breaker closes (a connect while suspended,
# see ``_register_connection``): that connect ended the outage it counted.

# Default per-request timeout; ``LOCAL_OPERATOR_MCP_TIMEOUT_MS`` overrides,
# config ``timeout`` (ms) refines, ``0`` disables.
#
# 300 s, DERIVED rather than guessed, and the derivation is the point: an earlier
# revision of this constant said 60 s on the belief that it matched the sibling
# CLI harness, which was true of codex only up to about v0.100. The sibling
# actually installed here reports ``codex-cli 0.147.0``, and its own source at
# that tag (``codex-rs/codex-mcp/src/rmcp_client.rs``, ``rust-v0.147.0``) reads:
#
#     pub(crate) const DEFAULT_STARTUP_TIMEOUT: Duration = Duration::from_secs(30);
#     pub(crate) const DEFAULT_TOOL_TIMEOUT: Duration = Duration::from_secs(300);
#
# So the number a caller must express parity with is 300, and a version-chasing
# constant is the wrong shape for this: it silently rots the moment upstream
# moves, and it rots in the direction that looks like a deliberate policy.
#
# THAT IS WHY THE BUDGETS THAT MATTER ARE NOW DECLARED, NOT INHERITED. A caller
# that cares (Minerva's risk-assessment tool server does) states the budget in
# the shared per-run MCP document, and both harnesses bind to that declared
# value — so no workload's behaviour depends on either client's default. This
# constant is only the floor under a server nobody declared, and it is set to
# the sibling's own figure so an undeclared server behaves the same on both.
#
# WHAT IT COSTS, STATED PLAINLY: this is 5x the 60 s this constant briefly held,
# and 10x the 30 s that is STILL SHIPPED in the packaged harness today — the
# release that carries this change is what actually moves a lop run off 30 s, so
# quoting one factor without saying which baseline it is against is how a
# document ends up disagreeing with itself.
# The timer's job is to bound a WEDGED server, not a slow-but-working one; a
# stdio child that has died is caught by the stream-pump failure path rather
# than by this timer, and 300 s still bounds a hang. A caller who wants a tighter
# bound for its own servers has two levers that take precedence — the
# ``LOCAL_OPERATOR_MCP_TIMEOUT_MS`` env override and a per-server ``timeout`` —
# and a deployment that declares budgets in its config never reaches this value
# at all.
DEFAULT_MCP_TIMEOUT_MS = 300_000.0
#: Upper bound (seconds) for ``resources/read`` calls on MCP UI resources so a
#: wedged server cannot hang widget rendering for the full 5-minute tool budget.
DEFAULT_MCP_RESOURCE_TIMEOUT_S = 30.0


class McpConnectionError(RuntimeError):
    """Raised when a server cannot be reached (deferred execute path)."""


class McpTransportError(McpConnectionError):
    """A server's TRANSPORT failed: the network, DNS, TLS, or the wire itself.

    Raised where the connect path would otherwise have to hand its caller an
    exception that says nothing about which layer failed, and it exists for two
    reasons that are the same reason:

    * **It settles.** A transport failure inside the streamable-HTTP transport
      reaches ``_connect_server`` as a bare ``CancelledError`` — anyio cancels
      the awaiting task when a task-group sibling dies, and the transport's own
      reader or writer dying is exactly what a refused connection, a DNS
      failure and a TLS error look like from there. That cancellation is
      indistinguishable, at that point, from the one a dispose or reload
      performs, so it was re-raised unchanged and read as a TEARDOWN by
      ``_finish_pending``, which drops those on purpose. The server then stayed
      in ``_startup_deferred`` for the life of the process: ``startup_settling``
      never went False, the outcome was never reportable, and because a settling
      outcome is deliberately silent, the ONE fault class that takes out several
      servers at once — the network — was the one that reported nothing at all.
      Measured on the reproduction in ``test_mcp_transport_failure.py``: two
      unreachable servers, 0 failures reported, and ``settling`` still True
      after 15 s of polling.
    * **It is labelled.** ``url`` and ``detail`` are what
      :func:`_transport_failure_text` turns into a line that names the network
      instead of quoting the SDK, so a fleet-wide outage reads as one
      connectivity problem rather than as nine unrelated MCP faults.

    Deliberately a SUBCLASS of :class:`McpConnectionError`, because a transport
    failure IS a connection failure and callers that reason about
    "connected or not" should not have to learn a second type. It is not
    caught by name anywhere under ``local_operator/``: the deferred execute
    path catches ``Exception`` (and re-reads the rendered text through the
    auth/transport classifiers), so nothing depends on the subclass lineage
    today — the reason to keep it is the semantic one, not a catch site.
    """

    def __init__(self, url: str | None, detail: str) -> None:
        self.url = url
        #: A token from :data:`_TRANSPORT_DETAIL_TEXT` ("timeout", "dns", …).
        self.detail = detail
        super().__init__(f"MCP transport failure for {url or 'a stdio server'}: {detail}")


#: Rendered forms that mean "an MCP server would not authorize us", matched as
#: SHAPE rather than as a prefix. Every one of these is a string this package
#: itself produces — ``McpAuthRequiredError``/``McpAuthChallengeError``'s own
#: ``__str__``, and the ``MCP error: <exc>`` envelope ``_execute_tool_call``
#: wraps a failed connection in — so the set is closed by construction rather
#: than by guessing at provider prose.
#:
#: A SERVER NAME is what makes the hint actionable, and it is why this cannot
#: be a prefix test the way the provider hint is: an MCP failure reaches the
#: transcript already wrapped ("MCP error: …"), quoted inside a tool result, or
#: appended to a turn's error, so the auth fact is rarely at position zero.
_MCP_AUTH_MARKERS = (
    "mcp oauth authorization required",
    "refused the connection (401)",
    "refused the connection (403)",
    "mcp authorization failed",
    "authorization expired",
    "rejected our credentials",
)


def is_mcp_auth_failure(rendered_error: str) -> bool:
    """Whether ``rendered_error`` is an MCP server refusing to authorize us."""
    if not rendered_error:
        return False
    haystack = rendered_error.lower()
    return any(marker in haystack for marker in _MCP_AUTH_MARKERS)


def mcp_auth_recovery_hint(rendered_error: str, remedy: str | None = None) -> str | None:
    """The local remedy for an MCP server that would not authorize us, or None.

    The provider-side :func:`~local_operator.providers.failover.auth_recovery_hint`
    cannot serve this case and must not be reused for it. It names
    ``/login <provider>`` and ``credential update <PROVIDER_API_KEY>``, which
    replace the MODEL provider's key — and an expired MCP grant on ``linear``
    has nothing to do with the Anthropic key. Sending a user to re-authorize a
    provider that was never broken is worse than saying nothing: they do the
    work, the failure persists, and the real cause is now further away.

    ``remedy`` is the SERVER-SPECIFIC advice, and this function deliberately
    cannot derive it. Which verb is truthful depends on facts that live on the
    manager — whether a grant is stored, whether the server can take an OAuth
    grant at all — so it is derived by
    :meth:`McpManager.auth_recovery_hint` through the ONE dispatcher that
    already answers that question (:meth:`McpManager._auth_failure_text`) and
    threaded in here. An earlier revision hard-coded ``/mcp reauth`` at this
    seam; that was wrong for two of the three real auth shapes (review R5), and
    naming a verb here again would reintroduce exactly that drift.

    WITHOUT a remedy this names no verb at all. ``/mcp`` lists every configured
    server with the failure recorded against it, so it is the one instruction
    that is true whatever the shape turns out to be — where guessing ``reauth``
    sends a never-logged-in user into a dead end (``_mcp_logout`` finds no row
    and ``_mcp_command`` returns without logging in).

    Returns ``None`` rather than the input unchanged, so callers can tell
    "no hint applies" from "hint applied" without comparing strings.
    """
    if not is_mcp_auth_failure(rendered_error):
        return None
    if remedy:
        return f"To fix: {remedy}."
    return "To fix: `/mcp` to see which server needs authorizing, and how."


def mcp_server_name_in(rendered_error: str, known_servers: Sequence[str]) -> str | None:
    """The configured server ``rendered_error`` is about, when exactly one is.

    Read out of the message rather than threaded down from the raise site,
    because the string is what the display surfaces actually hold — the same
    reason the provider hint works on rendered text. Quoted forms are what this
    package emits (``MCP server 'linear' …``), so they are tried first and a
    bare substring is the fallback for the URL-shaped messages.

    The loose pass is ANCHORED ON WORD BOUNDARIES, which is not cosmetic: an
    unanchored substring matched inside a URL path, so a server named ``git``
    was named out of ``https://example.com/git-things`` and reported as the
    unambiguous answer (review R6). Short generic names — ``git``, ``api``,
    ``db`` — are exactly the plausible ones. ``-`` is common in server names
    and is NOT a word character, so the boundary is built from an explicit
    non-name-character class rather than ``\\b``, which would fire inside
    ``minerva-qa``.

    ``.`` is deliberately EXCLUDED from that class even though names may
    contain it, because a dot is what a hostname puts on both sides of the
    name this pass exists to find. Every real auth failure here is URL-shaped
    — ``McpAuthChallengeError`` renders the URL, never the configured name —
    so treating ``.`` as name-internal made ``linear`` unmatchable inside
    ``mcp.linear.app`` and the loose pass resolved NOTHING, silently
    downgrading every actionable ``run /mcp reauth linear`` to the generic
    referral (review R9/U9). R6 stays closed without it: the ``/git-things``
    case is blocked by the ``-``, not by the ``.``.

    AMBIGUITY YIELDS None, deliberately: naming the wrong server is the exact
    failure this whole remediation is about, so two candidates means the
    caller falls back to the unnamed hint that tells the user how to look.
    """
    if not rendered_error:
        return None
    haystack = rendered_error.lower()
    quoted = [name for name in known_servers if f"'{name.lower()}'" in haystack]
    if len(quoted) == 1:
        return quoted[0]
    loose = [name for name in known_servers if name and _names_server(haystack, name.lower())]
    if len(loose) == 1:
        return loose[0]
    return None


#: What may NOT abut a server name for a loose match to count, so a match
#: inside a longer identifier or URL segment (``git`` in ``/git-things``) is
#: rejected while ``minerva-qa`` still matches its own hyphen. ``.`` is
#: omitted on purpose: it is the hostname separator these messages are built
#: from, so counting it here makes a name unmatchable in the very URL that
#: carries it (see :func:`mcp_server_name_in`).
_NAME_CHAR = re.compile(r"[0-9a-z_-]")


def _names_server(haystack: str, name: str) -> bool:
    """Whether ``name`` appears in ``haystack`` as a whole token."""
    start = haystack.find(name)
    while start != -1:
        before = haystack[start - 1] if start else ""
        after = haystack[start + len(name) : start + len(name) + 1]
        if not _NAME_CHAR.match(before or " ") and not _NAME_CHAR.match(after or " "):
            return True
        start = haystack.find(name, start + 1)
    return False


def _unwrap_auth_required(exc: BaseException) -> BaseException:
    """Surface a :class:`McpAuthRequiredError` wrapped in an ``ExceptionGroup``.

    The streamable-HTTP transport runs its auth flow inside an anyio TaskGroup,
    which wraps any exception the redirect handler raises in an
    ``ExceptionGroup`` — and that group can itself be nested inside the
    ``ClientSession`` task group's own group, so the auth error may arrive at
    ANY depth. Callers that need to RECOGNISE an auth requirement (the startup
    toast, the reconnect breaker, ``/mcp login``) would otherwise see only
    ``"unhandled errors in a TaskGroup"`` and treat a recoverable grant as an
    opaque transport failure. This walks the group's LEAVES (``subgroup``
    preserves nesting structure, so ``matches.exceptions[0]`` can be another
    group) and returns the first auth error found, else the original exception
    unchanged.
    """
    if isinstance(exc, McpAuthRequiredError):
        return exc
    if isinstance(exc, BaseExceptionGroup):
        matches = exc.subgroup(McpAuthRequiredError)
        if matches is not None:
            # A connect raises at most ONE auth error, so the first leaf is the
            # whole story; flattening keeps the re-raise a single clean type.
            stack: list[BaseException] = [matches]
            while stack:
                candidate = stack.pop()
                if isinstance(candidate, McpAuthRequiredError):
                    return candidate
                if isinstance(candidate, BaseExceptionGroup):
                    stack.extend(candidate.exceptions)
    return exc


def _settle_future_error(future: asyncio.Future[ServerConnection] | None, exc: Exception) -> None:
    """Set an exception on ``future`` and consume it so waiters raise cleanly.

    ``None`` is a no-op on purpose: every caller reaches for the waiter with
    ``dict.get``/``dict.pop``, and "there was nobody parked on this server"
    is the ordinary case, not an error.
    """
    if future is not None and not future.done():
        future.set_exception(exc)
        future.exception()  # mark retrieved; waiters still see the raise


def read_result_normalization_mode() -> str:
    """Read ``mcp.result_normalization`` at CALL time; the default on any trouble.

    A fresh ``ConfigManager`` per result keeps the key LIVE in ``/settings``,
    as ``tools.builtin._search_interception_config`` does, and gives an A/B
    harness (or an operator chasing a link-list payload) a per-call switch.
    The unreadable-config probe runs first for that reader's reason:
    ``ConfigManager`` MOVES a broken file aside instead of raising, and a tool
    result must never be the thing that renames the operator's config. An
    unknown value also falls back to the default rather than raising -- config
    trouble must never fail a tool call that already succeeded.
    """
    try:
        from local_operator.config import CONFIG_FILE_NAME, ConfigManager
        from local_operator.paths import config_dir
        from local_operator.tools.shell_env import _config_file_is_unreadable

        if _config_file_is_unreadable(config_dir() / CONFIG_FILE_NAME):
            return RESULT_NORMALIZATION_DEFAULT
        value = ConfigManager(config_dir()).get_nested_value(
            RESULT_NORMALIZATION_PATH, RESULT_NORMALIZATION_DEFAULT
        )
    except Exception:  # noqa: BLE001 — config trouble must never fail a result
        return RESULT_NORMALIZATION_DEFAULT
    if value is False:
        # YAML 1.1 reads a hand-typed bare ``off`` as boolean False; the
        # operator meant the escape hatch, so honour it rather than ignore it.
        return "off"
    return value if value in RESULT_NORMALIZATION_MODES else RESULT_NORMALIZATION_DEFAULT


def read_search_snippet_chars() -> int:
    """Read ``mcp.search_snippet_chars`` at CALL time; the default on any trouble.

    Same contract as :func:`read_result_normalization_mode` (live per call,
    never renames a broken config, never fails a result). A hand-typed bare
    ``off``/``false`` (YAML boolean False) means 0, "keep snippets whole". A
    hand-edited whole number above ``SEARCH_SNIPPET_CHARS_MAX`` is clamped to
    the max: the operator asked for long snippets, and the max already keeps
    every measured snippet whole, so 400 would be the opposite of their intent.
    Anything else that is not a whole number ``>= 0`` (negative, text,
    ``true``) falls back to the default.
    """
    try:
        from local_operator.config import CONFIG_FILE_NAME, ConfigManager
        from local_operator.paths import config_dir
        from local_operator.tools.shell_env import _config_file_is_unreadable

        if _config_file_is_unreadable(config_dir() / CONFIG_FILE_NAME):
            return SEARCH_SNIPPET_CHARS_DEFAULT
        value = ConfigManager(config_dir()).get_nested_value(
            SEARCH_SNIPPET_CHARS_PATH, SEARCH_SNIPPET_CHARS_DEFAULT
        )
    except Exception:  # noqa: BLE001 — config trouble must never fail a result
        return SEARCH_SNIPPET_CHARS_DEFAULT
    if value is False:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        return SEARCH_SNIPPET_CHARS_DEFAULT
    if value < 0:
        return SEARCH_SNIPPET_CHARS_DEFAULT
    return min(value, SEARCH_SNIPPET_CHARS_MAX)


def read_result_text_rendering() -> bool:
    """Read ``mcp.result_text_rendering`` at CALL time; the default on any trouble.

    Same contract as :func:`read_result_normalization_mode` (live per call,
    never renames a broken config, never fails a result). Only a real YAML
    boolean counts: a hand-typed ``off``/``no`` is already ``False`` in YAML
    1.1, and anything else (a string, a number) keeps the default rather
    than guessing.
    """
    try:
        from local_operator.config import CONFIG_FILE_NAME, ConfigManager
        from local_operator.paths import config_dir
        from local_operator.tools.shell_env import _config_file_is_unreadable

        if _config_file_is_unreadable(config_dir() / CONFIG_FILE_NAME):
            return RESULT_TEXT_RENDERING_DEFAULT
        value = ConfigManager(config_dir()).get_nested_value(
            RESULT_TEXT_RENDERING_PATH, RESULT_TEXT_RENDERING_DEFAULT
        )
    except Exception:  # noqa: BLE001 — config trouble must never fail a result
        return RESULT_TEXT_RENDERING_DEFAULT
    return value if isinstance(value, bool) else RESULT_TEXT_RENDERING_DEFAULT


def _format_with_normalization_setting(
    result: Any,
    tool_call_id: str,
    tool_label: str,
    context: ToolContext,
    *,
    producer_scope: str | None,
    machine_read: bool,
    mcp_tool_name: str = "",
    seen_urls: SeenUrlLedger | None = None,
    snapshot_diffs: SnapshotDiffLedger | None = None,
    server_name: str = "",
    tool_ui_resource_uri: str | None = None,
    plugin_ui_views: Sequence[Any] | None = None,
    plugin_attribution: Mapping[str, Any] | None = None,
    resolve_plugin_ui: Callable[[], tuple[Sequence[Any], Mapping[str, Any]]] | None = None,
    allowed_ui_tools: Collection[str] | None = None,
) -> ToolResult:
    """``format_mcp_result`` under the live ``mcp.result_normalization`` mode.

    Runs in the worker thread, so the per-call config read (file I/O) stays off
    the event loop. A result the HARNESS parses (a monitor tick, a built-in's
    delegate) is never normalized: its text is compared against a baseline an
    already-armed monitor stored, or ``json.loads``-ed by a built-in that
    renders its own output, so it must stay the server's bytes -- the same
    reason the dropped-argument note skips those calls.

    ``mcp.search_snippet_chars`` is read only for a search tool under a
    normalizing mode, so every other call keeps its single config read.
    """
    normalization = "off" if machine_read else read_result_normalization_mode()
    snippet_chars = 0
    if normalization != "off" and is_search_tool(mcp_tool_name):
        snippet_chars = read_search_snippet_chars()
    # Read only under a normalizing mode: ``off`` stays one config read and
    # byte-identical, and a machine-read result never reaches the model, so
    # it neither renders nor records URLs in the session's ledger.
    text_rendering = normalization != "off" and read_result_text_rendering()
    resolved_views = plugin_ui_views
    resolved_attr = plugin_attribution
    if not machine_read and resolve_plugin_ui is not None:
        resolved_views, resolved_attr = resolve_plugin_ui()
    return format_mcp_result(
        result,
        tool_call_id,
        tool_label,
        context,
        producer_scope=producer_scope,
        normalization=normalization,
        mcp_tool_name=mcp_tool_name,
        search_snippet_chars=snippet_chars,
        seen_urls=None if machine_read else seen_urls,
        snapshot_diffs=None if machine_read else snapshot_diffs,
        text_rendering=text_rendering,
        server_name=server_name,
        tool_ui_resource_uri=None if machine_read else tool_ui_resource_uri,
        plugin_ui_views=None if machine_read else resolved_views,
        plugin_attribution=None if machine_read else resolved_attr,
        allowed_ui_tools=None if machine_read else allowed_ui_tools,
    )


def resolve_mcp_timeout_s(cfg: MCPServerConfig | None) -> float | None:
    """Resolve the client-side request timeout in seconds (``None`` = off).

    Precedence: ``LOCAL_OPERATOR_MCP_TIMEOUT_MS`` env > ``config.timeout`` >
    :data:`DEFAULT_MCP_TIMEOUT_MS`; ``0`` disables the timeout entirely
    (established behavior).

    The default's VALUE is deliberately not restated here. Spelling it out is how
    this docstring came to promise "30 s" while the constant above it said 60 --
    documentation that disagrees with its code is how the next reader re-derives
    the wrong budget, which is exactly what happened once already. The constant is
    the single place the number lives; this function is the single place the
    precedence lives.
    """
    env_raw = os.environ.get("LOCAL_OPERATOR_MCP_TIMEOUT_MS")
    if env_raw is not None:
        try:
            ms = float(env_raw)
        except ValueError:
            ms = DEFAULT_MCP_TIMEOUT_MS
    elif cfg is not None and cfg.timeout is not None:
        ms = float(cfg.timeout)
    else:
        ms = DEFAULT_MCP_TIMEOUT_MS
    return None if ms <= 0 else ms / 1000.0


# ---------------------------------------------------------------------------
# stdio transport with the established platform spawn rules
# ---------------------------------------------------------------------------

# Argument bytes cmd.exe delivers unchanged without quoting (CMD_SAFE_ARG).
_CMD_SAFE_ARG_RE = re.compile(r"^[A-Za-z0-9#$*+\-./:?@\\_]+$")
_WINDOWS_BATCH_EXTENSIONS = {".cmd", ".bat"}


def _assert_cmd_batch_token(value: str, kind: str) -> None:
    """Reject bytes that cannot round-trip a ``cmd.exe /c`` command line."""
    if any(ch in value for ch in "\0\r\n"):
        raise ValueError(f"Windows batch MCP {kind} cannot contain NUL, CR, or LF characters")


def escape_cmd_quoted_interior(value: str) -> str:
    """Escape the interior of a cmd.exe-quoted token (BatBadBut, CVE-2024-24576).

    Percent becomes ``%%cd:~,%`` (expands to a literal ``%``), quotes are
    doubled, and backslash runs preceding a quote — including the caller's
    closing quote — are doubled so ``CommandLineToArgvW`` delivers them
    literally. Implements the standard cmd.exe interior-quoting rule.
    """
    out: list[str] = []
    backslashes = 0
    for ch in value:
        if ch == "\\":
            backslashes += 1
            out.append(ch)
        elif ch == '"':
            out.append("\\" * backslashes)
            out.append('""')
            backslashes = 0
        elif ch == "%":
            out.append("%%cd:~,%")
            backslashes = 0
        else:
            backslashes = 0
            out.append(ch)
    out.append("\\" * backslashes)  # keep a trailing run literal before the closing quote
    return "".join(out)


def escape_cmd_batch_arg(arg: str) -> str:
    """Escape one argument for cmd.exe's pre-parse; quotes only when needed."""
    _assert_cmd_batch_token(arg, "argument")
    needs_quotes = len(arg) == 0 or arg.endswith("\\") or not _CMD_SAFE_ARG_RE.match(arg)
    return f'"{escape_cmd_quoted_interior(arg)}"' if needs_quotes else arg


def build_cmd_exe_argv(comspec: str, command: str, args: list[str]) -> list[str]:
    """Build the ``cmd.exe /d /e:ON /v:OFF /c "<line>"`` argv for batch shims.

    ``/e:ON`` keeps extensions on (required for the ``%%cd:~,%`` percent
    trick); ``/v:OFF`` disables delayed expansion.
    """
    _assert_cmd_batch_token(command, "command")
    line = f'""{escape_cmd_quoted_interior(command)}"'
    for arg in args:
        line += f" {escape_cmd_batch_arg(arg)}"
    line += '"'
    return [comspec, "/d", "/e:ON", "/v:OFF", "/c", line]


def build_stdio_argv(command: str, args: list[str]) -> list[str]:
    """Resolve the argv for a Windows stdio server; identity on other platforms.

    Batch files (``.cmd``/``.bat``) and unresolvable bare commands go through
    ``cmd.exe`` with BatBadBut escaping; everything else launches directly.
    POSIX returns ``[command, *args]`` unchanged — the platform rule there is
    the session-detach flag, handled at spawn time.
    """
    if sys.platform != "win32":
        return [command, *args]

    resolved = shutil.which(command)
    if resolved is None:
        for ext in (".cmd", ".bat", ".exe", ".ps1"):
            if path := shutil.which(f"{command}{ext}"):
                resolved = path
                break
    needs_cmd_exe = resolved is None or Path(resolved).suffix.lower() in _WINDOWS_BATCH_EXTENSIONS
    if not needs_cmd_exe:
        return [resolved, *args]
    comspec = os.environ.get("COMSPEC") or "cmd.exe"
    return build_cmd_exe_argv(comspec, resolved or command, args)


def win32_process_target(argv: list[str]) -> str:
    """Single-string command line for ``anyio.open_process`` on Windows (MCP-10).

    Passing a STRING (not a list) makes the spawn use the raw command line
    and skip ``list2cmdline`` re-escaping — the only way the BatBadBut
    escaping in a ``cmd.exe /c`` payload reaches ``CreateProcess`` verbatim.
    Tokens needing quotes were already quoted by the escaper; ``argv[0]`` is
    always quoted defensively.
    """
    return f'"{argv[0]}" {" ".join(argv[1:])}'


def stdio_start_new_session() -> bool:
    """Whether stdio servers spawn detached (their own session).

    POSIX except macOS: ``True`` (setsid) so terminal job control (Ctrl+Z
    SIGTSTP, background-read SIGTTIN) cannot stop the server and block the
    read loop on silent pipes. macOS: ``False`` — LaunchServices/TCC
    attributes Apple Events automation to the responsible terminal only while
    the child stays in the inherited session (a real macOS automation bug). Windows:
    ``False`` (Job Objects own tree termination there).
    """
    return sys.platform not in ("win32", "darwin")


# ---------------------------------------------------------------------------
# Child output containment
# ---------------------------------------------------------------------------

#: Environment that asks a stdio child not to decorate its output.
#:
#: This is the BRACES, not the belt, and the measurement says so plainly.
#: MEASURED 2026-08-11 against ``workspace-mcp`` 1.23.1 — the server the defect
#: was reported on — with its stderr on a real PTY:
#:
#: ===============================  ==========  =======
#: child stderr                     bytes       artwork
#: ===============================  ==========  =======
#: PTY, ``TERM=xterm-256color``     3289        yes
#: PTY, all of ``CHILD_QUIET_ENV``  2391        yes
#: PIPE                            **303**      **no**
#: ===============================  ==========  =======
#:
#: So these variables do NOT stop this server drawing its logo: it decides on
#: ``isatty()``, and only redirecting the stream (see ``_stdio_transport``)
#: actually silences it. What they buy is the ~900 bytes of colour escapes
#: between rows one and two, which would otherwise be written into the log
#: file and corrupt ``less``/``tail`` there instead of on the frame.
#:
#: Kept for that, and because the next third-party server will differ — one
#: that renders unconditionally is exactly the case the stream redirect
#: handles and the environment does not, and vice versa.
#:
#: EVERY ENTRY HERE TURNS COLOUR OFF BY ITS OWN CONVENTION, and that is a
#: harder rule than it looks. ``FORCE_COLOR`` and ``CLICOLOR_FORCE`` were in
#: this dict set to ``"0"``, which reads like an opt-out and is not one:
#: force-color.org senses PRESENCE, so Rich takes ``FORCE_COLOR=0`` as "yes, I
#: am a terminal" (``rich/console.py``: ``if force_color is not None: return
#: force_color != ""``). MEASURED on a pipe — where the child had already
#: given up on colour — adding ``FORCE_COLOR=0`` to the rest of this dict
#: turned ``b'LOGO\n'`` back into ``b'\x1b[1mLOGO\x1b[0m\n'`` for a server
#: whose config restores ``TERM``; ``test_the_quiet_env_actually_silences_rich``
#: keeps that measurement running. ``CLICOLOR_FORCE=0`` is inert in Rich by the
#: same measurement and by bixense's spec (force only when non-zero), but it is
#: presence-sensed elsewhere and buys nothing here, so it goes with it.
#: Both are gone, and leaving them UNSET is the whole of the fix: this dict is
#: not merged into the operator's own environment but into
#: ``get_default_environment()``, which copies an allowlist
#: (``DEFAULT_INHERITED_ENV_VARS``: ``HOME``, ``LOGNAME``, ``PATH``, ``SHELL``,
#: ``TERM``, ``USER``) and nothing else, so a ``FORCE_COLOR`` in the shell that
#: launched us cannot reach a server either. What is left here is only opt-OUT
#: switches: ``NO_COLOR`` (https://no-color.org, presence disables),
#: ``TERM=dumb``, ``CLICOLOR=0`` (bixense.com/clicolors), and ``PY_COLORS=0``.
#: Before adding another, check that its documented sense is "off" and not
#: "force" — and that its off value is a VALUE and not an absence.
#:
#: A server that wants any of them back sets it in its config ``env``, which is
#: merged last and wins.
CHILD_QUIET_ENV: dict[str, str] = {
    "NO_COLOR": "1",
    "TERM": "dumb",
    "CLICOLOR": "0",
    "PY_COLORS": "0",
}

#: How long teardown waits for the stderr pump after the child has exited. The
#: pipe is normally at EOF already and this returns instantly; the bound only
#: bites when a surviving descendant still holds the write end, and there is
#: nothing more of the SERVER's own output to wait for in that case. Kept
#: short even though ``disconnect_all`` now closes connections concurrently:
#: any single stdio server still pays it inline on ``/mcp reconnect`` and
#: ``disconnect_server``, where nothing overlaps it.
STDERR_DRAIN_GRACE_S = 0.25

#: Grace a stdio server gets at each rung of teardown (stdin EOF, then
#: SIGTERM, then SIGKILL) before escalation to the next rung. The wait is
#: event-driven — ``process.wait()`` wakes the moment the child exits — so a
#: prompt server pays nothing and only a stubborn one sits out a rung. The
#: value preserves the budget of the 0.1 s polling loop it replaced (20 ticks
#: per rung); what changed is the wake latency, not the patience.
STDIO_EXIT_GRACE_S = 2.0

#: Bound on closing ONE connection's exit stack (see
#: :meth:`McpManager._teardown_connection`). Bounded at all because a remote
#: transport's close is network I/O — the streamable-HTTP transport DELETEs
#: its session on an HTTP client whose connect timeout alone is 30 s — and a
#: dead network must not be able to hold quit hostage for that long. Five
#: seconds matches the session's other dispose bounds (turn abort, browser
#: close, title flush): comfortably above any healthy close, and a pause a
#: person will sit through once rather than a hang they will kill -9.
CONNECTION_TEARDOWN_TIMEOUT_S = 5.0

#: Stderr lines retained per stdio server for the failure report. A Python
#: traceback plus the banner that preceded it fits inside this; a chatty server
#: cannot pin more than this many lines of memory per connection.
STDERR_TAIL_LINES = 50

#: Longest stderr line kept whole. A server that writes without ever emitting a
#: newline must not turn into an unbounded log record.
STDERR_LINE_LIMIT = 2_000

#: How many trailing stderr lines are quoted into a failed connect's error
#: text, and how many characters of them. That message is rendered whole by the
#: transcript notice and by ``/mcp`` — only the toast truncates — so a server
#: whose last words are a 2000-character line must not become a wall of text
#: where a reason belongs. The full tail is in the log.
STDERR_QUOTED_LINES = 2
STDERR_QUOTED_CHARS = 200


class McpServerStderr:
    """One stdio child's stderr: into the session log, never onto the terminal.

    A stdio MCP server speaks protocol on stdout, so the SDK captures that. Its
    stderr used to be inherited (``stderr=None`` on the spawn), which put every
    byte the child logged straight onto the file descriptor Textual is painting
    — reproduced as 2508 bytes of Rich artwork tearing the boot splash in half.

    Discarding it is not an option either: a missing credential, a bad config
    or a crash on startup is reported on exactly this stream, and it is the
    only answer a user has to "why did my server not start". So it follows the
    convention the rest of the app already uses for output that cannot go on
    screen (``local_operator.logger.file_logging``): every line becomes a log
    record, under a per-server logger name so ``grep`` finds one server's
    output, and the tail is retained so a failure can be reported WITH its
    cause instead of as a bare transport error.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        # Per-server child logger: a record's own name says which server wrote
        # it, and `logging` levels can then silence one noisy server without
        # silencing the manager's own diagnostics.
        self._log = logging.getLogger(f"local_operator.mcp.server.{name}")
        self._tail: deque[str] = deque(maxlen=STDERR_TAIL_LINES)
        self._reported = False

    def feed(self, line: str) -> None:
        """Record one line of the child's stderr."""
        # Stripped: the child may ignore CHILD_QUIET_ENV, and a raw CSI in the
        # log file corrupts `less`/`tail` the same way it corrupted the frame.
        from local_operator.mcp.redaction import scrub

        text = scrub(strip_control_sequences(line)).rstrip()
        if not text:
            return
        if len(text) > STDERR_LINE_LIMIT:
            text = text[:STDERR_LINE_LIMIT] + " …[truncated]"
        self._tail.append(text)
        # INFO, not WARNING: an ordinary server's startup chatter is not a
        # problem, and the TUI's log file is opened at INFO
        # (`configure_cli_logging`), so this is visible without being alarming.
        # The failure path re-reports the tail at ERROR below.
        self._log.info("%s", text)

    @property
    def captured(self) -> bool:
        """Whether the child said anything at all on stderr."""
        return bool(self._tail)

    def tail_text(self) -> str:
        """The retained tail as one block of text, scrubbed at READ time.

        Scrubbed twice on purpose. ``feed`` already scrubbed these bytes before
        they were retained, which is the control; this read-time pass covers the
        one ordering the write-time pass cannot — a credential registered AFTER
        a line was retained (a value entered mid-session, then a retry that
        quotes an older line). It costs one scan of at most
        ``STDERR_TAIL_LINES`` lines, and the alternative is a retained line that
        was unsafe by the time anybody read it.
        """
        from local_operator.mcp.redaction import scrub

        return scrub("\n".join(self._tail))

    def quoted_tail(self, lines: int = STDERR_QUOTED_LINES) -> str:
        """The last few lines, joined and bounded, for a one-line error message.

        Scrubbed at READ time for the same reason :meth:`tail_text` is: ``feed``
        scrubbed these bytes before they were retained, which covers a value
        that was already registered, but a credential entered mid-session and
        then quoted by a retry of an OLDER line would go out raw — and this is
        the method ``explain`` builds the raised error from, not a display-only
        helper. Two read paths over one deque must not disagree about the same
        bytes (agent review R-3).

        The ``" / "`` join is a residual LIMIT rather than a scrubbed sink: a
        value the child itself split across a newline comes back reassembled by
        it (``invalid token: synthetic-to / ken-abcdefghijklmnop``). No
        line-oriented sink can know two lines were one token, so this is
        recorded rather than fixed.
        """
        from local_operator.mcp.redaction import scrub

        text = scrub(" / ".join(list(self._tail)[-lines:]))
        if len(text) <= STDERR_QUOTED_CHARS:
            return text
        return text[:STDERR_QUOTED_CHARS].rstrip() + "…"

    def report_failure(self, reason: str) -> None:
        """Log the retained tail at ERROR, once, when the server failed.

        Once: the connect path and the transport teardown both notice the same
        dead child, and one failure deserves one report.
        """
        from local_operator.mcp.redaction import scrub

        reason = scrub(reason)
        if self._reported or not self._tail:
            return
        self._reported = True
        self._log.error(
            "MCP server %r %s; its last %d stderr line(s) follow:\n%s",
            self.name,
            reason,
            len(self._tail),
            self.tail_text(),
        )

    def explain(self, exc: Exception) -> Exception:
        """``exc``, restated with the child's own last words when it has any.

        A stdio server that dies during the handshake surfaces as a transport
        error whose text ("") says nothing at all, while the reason it died is
        sitting in the tail. This is what puts that reason in
        ``McpStartupOutcome.failures`` and therefore in the TUI's notice.

        Both arms return text that is already scrubbed: the tail arm because it
        is BUILT from ``detail``, the tail-less one because
        ``sanitize_exception`` has rewritten the exception's own message IN
        PLACE — ``args`` for a builtin, and ``error.message`` for the SDK's
        ``MCPError``, which is the shape a server echoing a rejected credential
        in a JSON-RPC error arrives in.
        """
        from local_operator.mcp.redaction import sanitize_exception, scrub

        # The cause's own text is sanitized IN PLACE, not dropped: the raised
        # exception keeps its chain (which the round reads as evidence) while the
        # value becomes unreachable through it. See `sanitize_exception`.
        sanitize_exception(exc)
        detail = scrub(str(exc)).strip() or type(exc).__name__
        if not self._tail:
            # No child to quote — every REMOTE transport (which spawns nothing)
            # and any stdio child that stayed quiet — so `exc` IS the diagnostic
            # and the caller publishes it verbatim: the connect round stores
            # `str()` of it in `_startup_failures`, which the toast, the
            # transcript notice, `/mcp` and the desktop projection all render.
            #
            # Returned UNCHANGED where the in-place pass left nothing to scrub,
            # rather than rebuilt from `detail` the way the tail arm is: a
            # rebuilt `McpConnectionError` would drop `McpTransportError`, and
            # `_is_network_failure` reads that TYPE off the raised object — it
            # walks exception groups, not `__cause__` — to decide whether a
            # failure may be called the user's connectivity being down. This is
            # the arm every HTTP connect takes, so it is where that label
            # matters most. The residual check keeps the guarantee either way.
            if scrub(str(exc)) == str(exc):
                return exc
            # Unreachable for the types raised here and by the SDKs (their text
            # lives in `args` or in `error.message`, both rewritten above); kept
            # as the fail-closed arm for a type composing its rendered text from
            # something neither pass can reach. Losing the transport label is
            # the lesser fault next to publishing a credential.
            return McpConnectionError(detail)
        return McpConnectionError(f"{detail}: {self.quoted_tail()}")


@asynccontextmanager
async def _stdio_transport(
    cfg: MCPStdioServerConfig,
    on_close: Callable[[], None],
    stderr_log: McpServerStderr,
    *,
    start_new_session: bool | None = None,
) -> AsyncIterator[TransportStreams]:
    """Spawn an MCP stdio server and pump newline-delimited JSON-RPC.

    An SDK-shaped transport context manager (yields ``(read_stream,
    write_stream)``) built directly on ``anyio.open_process`` so we control
    the platform spawn rules the SDK hardcodes differently (see
    :func:`stdio_start_new_session`). ``on_close`` fires once when the
    connection can no longer carry traffic (process exit or pump failure).
    ``stderr_log`` receives everything the child writes to stderr; see
    :class:`McpServerStderr` for why it may not reach the terminal.
    """
    import anyio
    import mcp.types as mcp_types
    from mcp.client.stdio import get_default_environment
    from mcp.shared.message import SessionMessage

    from local_operator.mcp.uv_tool_exec import (
        is_uvx_candidate,
        resolve_uv_tool_command,
    )

    env = get_default_environment() | CHILD_QUIET_ENV | dict(cfg.env or {})
    cwd = cfg.cwd or None
    command, args = cfg.command, list(cfg.args)
    # A bare `uvx <tool>` whose tool is installed is launched as the tool's own
    # console script: `uvx` would otherwise stay alive as the server's parent
    # holding ~/.cache/uv/.lock for the session's lifetime, and one holder per
    # session blocks `uv cache prune` forever (see uv_tool_exec's docstring for
    # the measurement and every fallback rule). Same args and cwd; the env gets
    # the two keys uvx itself adds (tool bin/ prepended to PATH, UV). Off the
    # event loop because the first lookup per (uv, env, cwd) runs `uv tool dir`,
    # bounded at 5 s (UV_TOOL_DIR_TIMEOUT_S) and then cached; the pure-string
    # pre-check keeps every non-uvx spawn free of a thread hop.
    direct = None
    if is_uvx_candidate(command, args):
        direct = await anyio.to_thread.run_sync(
            lambda: resolve_uv_tool_command(command, args, env=env, server_env=cfg.env, cwd=cwd)
        )
    if direct is not None:
        command, args = direct.command, direct.args
        env = env | direct.env
    argv = build_stdio_argv(command, args)

    # stderr on a PIPE, never inherited. `stderr=None` handed the child the
    # parent's own fd 2, so a server's startup banner landed on top of the
    # Textual frame (the reported defect). The pump below drains it into the
    # session log; leaving the pipe unread would eventually block the child on
    # a full 64 KiB buffer, which is why the pump is not optional.
    kwargs: dict[str, Any] = {"env": env, "stderr": subprocess.PIPE, "cwd": cwd}
    target: str | list[str]
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        # The pre-escaped cmd.exe command line must reach CreateProcess
        # verbatim: passing a single string bypasses list2cmdline, which
        # would re-quote the BatBadBut escaping in the ``/c`` payload.
        # Deferred: npm cmd-shims whose fallback interpreter is node are not
        # yet bypassed straight to node.
        target = win32_process_target(argv)
    else:
        kwargs["start_new_session"] = (
            stdio_start_new_session() if start_new_session is None else start_new_session
        )
        target = argv

    process = await anyio.open_process(target, **kwargs)
    assert process.stdin is not None and process.stdout is not None

    read_writer, read_stream = anyio.create_memory_object_stream[SessionMessage | Exception](0)
    write_stream, write_reader = anyio.create_memory_object_stream[SessionMessage](0)

    closed_fired = False

    def _fire_close() -> None:
        nonlocal closed_fired
        if not closed_fired:
            closed_fired = True
            with suppress(Exception):
                on_close()

    async def _stdout_pump() -> None:
        from anyio.streams.text import TextReceiveStream

        assert process.stdout is not None
        stdout = TextReceiveStream(process.stdout, encoding="utf-8", errors="replace")
        try:
            async with read_writer:
                buffer = ""
                async for chunk in stdout:
                    lines = (buffer + chunk).split("\n")
                    buffer = lines.pop()
                    for line in lines:
                        if not line.strip():
                            continue
                        try:
                            message = mcp_types.jsonrpc_message_adapter.validate_json(
                                line, by_name=False
                            )
                            await read_writer.send(SessionMessage(message))
                        except ValueError as exc:
                            await read_writer.send(exc)
        except Exception:
            logger.debug("stdio stdout pump ended for %r", cfg.command, exc_info=True)
        finally:
            _fire_close()

    async def _stdin_pump() -> None:
        assert process.stdin is not None
        try:
            async with write_reader:
                async for session_message in write_reader:
                    data = session_message.message.model_dump_json(
                        by_alias=True, exclude_unset=True
                    )
                    await process.stdin.send((data + "\n").encode("utf-8"))
        except Exception:
            logger.debug("stdio stdin pump ended for %r", cfg.command, exc_info=True)
        finally:
            _fire_close()

    stderr_drained = anyio.Event()

    async def _stderr_pump() -> None:
        """Drain the child's stderr into ``stderr_log``, line by line.

        Deliberately does NOT fire ``on_close``: stderr reaching EOF says
        nothing about whether the protocol channel still carries traffic, and a
        server that closes stderr early would otherwise be treated as dead.
        """
        from anyio.streams.text import TextReceiveStream

        stderr = process.stderr
        if stderr is None:  # pragma: no cover - PIPE always yields one
            stderr_drained.set()
            return
        from local_operator.mcp.redaction import StderrRedactor, values

        # Line-bounded holdback: this sink must hand over a COMPLETE line as soon
        # as it arrives (see the class), because a child that prints its startup
        # line and then goes quiet is the normal case for a stdio server.
        redactor = StderrRedactor(values())
        text_stream = TextReceiveStream(stderr, encoding="utf-8", errors="replace")
        try:
            buffer = ""
            async for chunk in text_stream:
                # Scrub BEFORE line splitting AND before the overflow bound: either
                # boundary may bisect a credential, and the retained line is what
                # the error path later quotes.
                chunk = redactor.feed(chunk.encode())
                lines = (buffer + chunk).split("\n")
                buffer = lines.pop()
                # A single unterminated line must not grow without bound: a
                # server printing a progress bar with \r and no \n would
                # otherwise accumulate in this buffer for the whole session.
                if len(buffer) > STDERR_LINE_LIMIT:
                    lines.append(buffer)
                    buffer = ""
                for line in lines:
                    stderr_log.feed(line)
            buffer += redactor.feed(b"", final=True)
            if buffer:
                stderr_log.feed(buffer)
        except Exception:
            logger.debug("stdio stderr pump ended for %r", cfg.command, exc_info=True)
        finally:
            stderr_drained.set()

    async def _stop() -> None:
        """Close stdin, give the server a grace window, then kill the tree.

        EVENT-DRIVEN: each rung awaits ``process.wait()`` under a deadline
        rather than polling ``returncode`` on a 0.1 s tick. The polling loop
        this replaced charged up to a full tick of pure latency per rung on
        every quit — a child that exited 1 ms after a poll still cost 99 ms —
        and teardown is exactly the path where that latency is user-visible
        (the terminal is already released; the user is watching the prompt).

        CANCELLATION-SAFE on purpose: ``_teardown_connection`` bounds the
        stack close, and the cancel it delivers on timeout lands on whichever
        await is current in here. Absorbing that cancel without killing the
        child would leak the process past the session — on Linux
        ``start_new_session`` detaches it from our process group entirely (see
        :func:`stdio_start_new_session`), so it would not even die with us.
        Kill first, then let the cancellation propagate.
        """
        try:
            stdin = process.stdin
            if stdin is not None:
                with suppress(Exception):
                    await stdin.aclose()
            with anyio.move_on_after(STDIO_EXIT_GRACE_S):
                await process.wait()
                return
            for stop_process in (process.terminate, process.kill):
                with suppress(Exception):
                    stop_process()
                with anyio.move_on_after(STDIO_EXIT_GRACE_S):
                    await process.wait()
                    return
        except asyncio.CancelledError:
            # The bounded teardown gave up on waiting; the child must not
            # outlive the session that owns it. ``kill`` is synchronous (one
            # signal), so this cannot itself block the cancellation.
            with suppress(Exception):
                process.kill()
            raise

    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(_stdout_pump)
            tg.start_soon(_stdin_pump)
            tg.start_soon(_stderr_pump)
            try:
                yield read_stream, write_stream
            finally:
                # Sampled BEFORE `_stop` closes stdin, because closing stdin is
                # how we ASK the server to leave: an exit status observed after
                # that is a response to the request, not a fault. Reading it
                # afterwards manufactured a failure on every clean quit — a
                # server that treats stdin EOF as an error exits non-zero on
                # being asked politely, and on Windows `Popen.terminate` is
                # `TerminateProcess(handle, 1)` so EVERY kill reports status 1
                # (found in review, reproduced).
                #
                # Non-zero rather than positive: a status we did not cause is
                # worth reporting whichever sign it has. A child SIGKILLed by
                # the OOM killer arrives as -9 and is exactly the death whose
                # last stderr lines someone will come looking for.
                died_unbidden = process.returncode
                with suppress(Exception):
                    await _stop()
                # Let the stderr pump finish before the cancel below kills it.
                # Without this wait a server that died DURING the handshake
                # loses the last lines of its own stderr — exactly the ones
                # saying why: `_stop` observes the exit the moment it happens,
                # which can be BEFORE the pump has consumed what is still
                # sitting in the pipe, and `_connect_server` quotes that tail
                # into the error the user is shown.
                #
                # Bounded because EOF is not guaranteed: the write end is held
                # by every process that inherited it, so a server that spawned
                # a grandchild (`uvx` doing the real work in a subprocess, for
                # one) keeps the pipe open past its own death, and MEASURED in
                # review that teardown then runs to the full bound (0.101 s
                # plain child vs 0.602 s with a surviving grandchild). Kept
                # short for that reason: by this point the direct child has
                # exited, so anything still holding the pipe is a descendant
                # whose output was never the server's own.
                with anyio.move_on_after(STDERR_DRAIN_GRACE_S):
                    await stderr_drained.wait()
                if died_unbidden is not None and died_unbidden != 0:
                    stderr_log.report_failure(f"exited with status {died_unbidden}")
                tg.cancel_scope.cancel()
    finally:
        _fire_close()


# ---------------------------------------------------------------------------
# Connection state
# ---------------------------------------------------------------------------


class McpSession(Protocol):
    """The ``ClientSession`` slice this manager drives.

    Structural on purpose: the SDK's ``ClientSession`` satisfies it, and so
    do the in-process fakes that stand in for a server in tests, without
    either side depending on the other. Only the two request methods the
    manager actually issues are declared.
    """

    async def list_tools(self, *, params: PaginatedRequestParams | None = None) -> ListToolsResult:
        """One page of ``tools/list``."""
        ...

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        read_timeout_seconds: float | None = None,
    ) -> CallToolResult:
        """Invoke one tool and wait for its result."""
        ...


class _AuthChallengeWatcher:
    """Records whether an HTTP MCP server answered 401/403 on this attempt.

    Installed as an httpx ``response`` event hook on the transport's client.
    It exists because the status code is destroyed downstream: the SDK turns a
    401 it cannot resolve into ``MCPError(-32603, 'Server returned an error
    response')`` — no status, no headers — which is the opaque text the user
    reported. Observing at the transport keeps the one fact the message needs.

    The hook is deliberately passive: it never raises and never reads the body
    (the body is a lazily-streamed SSE payload, and touching it here would
    consume the stream the SDK is about to parse). The connect's error path
    decides what to do with the observation.

    Three properties are load-bearing, and all three are regression-tested:

    - **The endpoint is matched semantically, not by string equality.** A
      server may canonicalize ``/mcp`` to ``/mcp/`` with a 307 and only then
      challenge; the SDK's client follows redirects, so the final response's
      request URL is not the configured string. Comparing raw text there
      dropped exactly the challenge the user needed to see (F1).
    - **The verdict belongs to the LAST request, not the last response.** The
      status is cleared when a new request to the endpoint *starts*, and set
      again only if that request comes back 401/403. Clearing on the response
      alone was not enough: a retry that dies at DNS/connect/TLS/read time
      produces no response at all, so the previous challenge stayed latched and
      a terminal NETWORK failure was reported as "run /mcp login" (F5, and the
      case F2's response-only fix missed). Binding to the request means an
      unanswered request leaves no verdict behind, which is the honest state.
    - **A redirect hop is not a verdict.** It is the client being sent
      elsewhere, and the request it triggers carries the challenge that
      matters.

    :attr:`saw_challenge` is the one piece of state that does NOT follow the
    last-request rule, and the reason it exists is the concession that rule
    costs. Clearing on ``begin`` is what keeps a dead retry honest, but it also
    throws away a challenge the peer really did answer: an SDK whose initialize
    POST gets a 401 and then gives up on a retry that never produces a response
    leaves the connect with NO verdict, and a reachable-but-refusing server gets
    reported as a network failure — the user is sent to diagnose a link that
    works instead of running ``/mcp login|reauth`` (QA round 1, Q1-1). So the
    observation is recorded a second time in a slot ``begin`` does not clear, and
    only the transport-failure path reads it (``_challenge_error``'s
    ``prefer_observed``): for every other shape the last-request verdict is the
    right one and F5 stands.

    The concession is bounded by the peer's own answer, and that bound is
    load-bearing: the latch is cleared by ANY endpoint response that is not a
    challenge — whatever its status, and 3xx excepted because a redirect hop is
    the client being sent elsewhere rather than a verdict (the early return in
    :meth:`observe`). That is wider than "the attempt was authorised", and
    deliberately so: the clear is a DISPROOF, not a verdict. It answers one
    question — did the peer speak on this endpoint during this attempt? — and a
    4xx/5xx answers it exactly as well as a 200, because the failure mode this
    guards is a later transport death being read as the peer never having
    spoken. The case that made the clear necessary is a 401 the attempt then
    SATISFIED — challenge, 200, and only then a transport death — where the
    latched verdict reported a proven-good grant as "run /mcp login" and, worse,
    wrote the durable OAuth-challenge record ``_challenge_error`` re-verdicts the
    next connect with (review round 2, R2-1).

    Narrowing the clear to 2xx was considered and rejected (review round 3,
    R3-1): it would re-arm the latch on the strength of a response the peer did
    NOT confirm as satisfied, and that sequence is not reachable anyway — the
    streamable-HTTP client opens its GET stream only on the ``initialized``
    notification and sends DELETE only once a session id exists, so neither can
    precede a challenge, and a peer 4xx/5xx surfaces as its own server error
    rather than as a transport death. This paragraph, like the class, follows the
    code: a future editor who wants the narrow form has to bring the evidence
    that it is reachable. So the latch survives exactly the one thing it exists
    for: a request that never got an answer at all.
    """

    def __init__(self, server_url: str) -> None:
        self.server_url = server_url
        self.status_code: int | None = None
        self._redirect_tag = object()
        #: The challenge seen at ANY point during this attempt, unlike
        #: :attr:`status_code`. One attempt, one watcher, so this never has to be
        #: reset BETWEEN attempts; it is cleared by an endpoint response that is
        #: not a challenge, which is what stops a satisfied 401 from outliving
        #: its truth (see the class docstring).
        self.saw_challenge: int | None = None

    async def begin(self, request: Any) -> None:
        """Invalidate the previous verdict as a new endpoint request starts.

        Installed as the httpx ``request`` hook. This is what makes the
        observation describe the request whose outcome is actually being
        classified: whatever happens next — a response, or a connection error
        that never produces one — the stale 401 from an earlier request is
        already gone.
        """
        try:
            if self._endpoint_key(str(request.url)) == self._endpoint_key(self.server_url):
                self.status_code = None
                # A teardown DELETE can succeed after tools/list failed. The
                # optional streamable-HTTP GET is not the dial's result either.
                if (observation := CONNECT_OBSERVATION.get()) and observation.tracks(request):
                    observation.endpoint_status = None
                    observation.recovery = None
        except Exception:  # noqa: BLE001 — an observer must never break a connect
            logger.debug("auth challenge request observation failed", exc_info=True)

    @staticmethod
    def _endpoint_key(url: str) -> str:
        """Comparable identity for one MCP endpoint.

        Drops the query (the SDK appends its own parameters), lowercases the
        scheme/host, and strips a trailing slash so a redirect that only
        canonicalizes the path still resolves to the same endpoint. Anything
        finer would re-introduce F1; anything coarser would start attributing
        a metadata probe's 401 to the connect.
        """
        parsed = urlsplit(url)
        path = parsed.path.rstrip("/")
        return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{path}"

    async def observe(self, response: Any) -> None:
        """Record this request's verdict from the MCP endpoint itself.

        Only the configured endpoint can establish an auth challenge, even
        when tracking a redirect for diagnostics. The same client also
        carries the OAuth provider's discovery and token requests, and a 401
        from a metadata probe is a normal part of discovery rather than the
        server refusing us — so such a response must neither set a verdict nor
        clear one.

        ``begin`` has already cleared :attr:`status_code` for this request, so
        this records the challenge and clears the LATENT latch rather than
        leaving it: the latch exists for a request that never gets an answer,
        and any answer that is not a challenge is the peer proving the endpoint
        is up and content — the state an earlier 401 must not outlive.
        """
        try:
            request = response.request
            endpoint = self._endpoint_key(str(request.url)) == self._endpoint_key(self.server_url)
            status = response.status_code
            observation = CONNECT_OBSERVATION.get()
            if observation is not None and (
                (endpoint and observation.tracks(request))
                or getattr(request, "extensions", {}).get("lop_mcp_dial") is self._redirect_tag
            ):
                if 300 <= status < 400:
                    # Both httpx clients copy request extensions along redirects.
                    # This tag stays off the wire and grants no challenge trust.
                    request.extensions["lop_mcp_dial"] = self._redirect_tag
                else:
                    observation.endpoint_status = status
            if not endpoint:
                return
            # 3xx is the redirect itself, not a verdict: the client is about to
            # re-request the canonical URL, and the request hook will clear the
            # slot again for that follow-up.
            if 300 <= status < 400:
                return
            if status in (401, 403):
                self.status_code = status
                self.saw_challenge = status
                return
            # Not a challenge: the peer answered this endpoint on this attempt,
            # so both slots go. The clear is a DISPROOF (the peer is speaking),
            # not a claim that the attempt was authorised, which is why any
            # non-auth status clears it rather than only a 2xx — see the class
            # docstring for why the wider form is the one the code keeps. Leaving
            # the latch here is what reported a 401 → 200 → transport-death
            # attempt as "run /mcp login" and wrote the durable OAuth-challenge
            # record with it (review round 2, R2-1; round 3, R3-1).
            self.status_code = None
            self.saw_challenge = None
        except Exception:  # noqa: BLE001 — an observer must never break a connect
            logger.debug("auth challenge observation failed", exc_info=True)


@dataclass
class ServerConnection:
    """One live MCP connection: session plus the resources that own it."""

    name: str
    # ``repr=False``: the config is not a secret in itself, but six registration
    # paths install one on a live connection and a dataclass repr prints every
    # field, so a future ``logger.debug("%r", conn)`` would be one edit away
    # from a header value in the log. See ``_connect_server`` for which config
    # a connection carries.
    config: MCPServerConfig = field(repr=False)
    # ``None`` only during the window in which the transport callbacks close
    # over this object while its session is still being constructed; use
    # :attr:`live_session` everywhere else.
    session: McpSession | None = None
    tools: list[Tool] = field(default_factory=list)
    stack: AsyncExitStack | None = None
    closed_event: asyncio.Event = field(default_factory=asyncio.Event)
    source: str = ""
    #: Task that entered ``stack``'s transport/session anyio cancel scopes.
    #: Those scopes belong to that task; closing them from another task cancels
    #: that task, so ``disconnect_all`` closes caller-task stacks in the caller.
    stack_task: asyncio.Task[Any] | None = field(default=None, repr=False, compare=False)
    #: Set for HTTP transports only: the hook that saw the real response
    #: statuses before the SDK flattened them into a generic ``MCPError``.
    auth_challenge: "_AuthChallengeWatcher | None" = None

    @property
    def live_session(self) -> McpSession:
        """The session, which every caller past the open handshake has."""
        session = self.session
        if session is None:
            raise McpConnectionError(f"MCP server {self.name!r} has no live session")
        return session


@dataclass
class McpLoadResult:
    """Outcome of one discovery round."""

    tools: list[AgentTool] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    connected_servers: list[str] = field(default_factory=list)


ToolsChangedCallback = Callable[[list[AgentTool]], Awaitable[None] | None]


MAX_CONCURRENT_APP_TOOL_CALLS = 24


class McpAppToolError(PermissionError):
    """Raised when an MCP App tool invocation violates scope, visibility, or concurrency caps."""


class McpToolMeta(TypedDict, total=False):
    """Origin bookkeeping for one minted tool name.

    ``agent_name`` is filled in by :meth:`McpManager._rebuild_agent_names`
    once collision suffixing has resolved, so it is absent from the entry a
    tool is first registered with.
    """

    server_name: str
    mcp_tool_name: str
    deferred: bool
    agent_name: str
    virtual: bool
    ui_resource_uri: str | None
    ui_visibility: tuple[str, ...]
    mcp_meta: dict[str, Any]


# Abort semantics: an abort racing a tool call raises ``asyncio.CancelledError``
# (MCP-16, "abort stays abort") so it propagates like any outer cancellation and
# is NEVER mapped to a tool error result by the call path.


def _tool_to_cache_entry(tool: Tool) -> dict[str, Any]:
    """Serialize one SDK ``Tool`` into the cache JSON shape.

    ``annotations`` must survive the round-trip: a cache-built tool is what a
    just-booted runtime registers before the live ``tools/list`` lands, and the
    monitor read-only rule (``annotations.readOnlyHint is True``) refused and
    struck watches on such tools because the hint had been dropped here. The
    dump is alias-spelled (``readOnlyHint``) because that is the wire key
    ``build_agent_tool`` and the read-only evaluator read; the key is omitted
    when the server declared none, so rows written before this field existed
    and rows for hint-less tools load identically. The cache digest hashes the
    server config only, never this payload, so adding the key neither
    invalidates a usable cache nor forces a re-auth.
    """
    entry: dict[str, Any] = {
        "name": tool.name,
        "description": tool.description or "",
        "inputSchema": tool.input_schema or {},
    }
    annotations = _dump_tool_annotations(getattr(tool, "annotations", None))
    if annotations:
        entry["annotations"] = annotations
    meta = extract_tool_meta(tool)
    if meta:
        entry["_meta"] = meta
    return entry


def _dump_tool_annotations(raw: Any) -> dict[str, Any] | None:
    """Return wire-spelled annotations, or ``None`` when there are none."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        return dict(raw) or None
    dump = getattr(raw, "model_dump", None)
    if dump is None:
        return None
    try:
        return dict(dump(by_alias=True, exclude_none=True, mode="json")) or None
    except Exception:  # noqa: BLE001 — an unreadable hint is "no hint"
        return None


class McpManager:
    """Owns every MCP connection for one working directory.

    A top-level session owns the manager it creates and must call
    ``disconnect_all`` on dispose; borrowers (future subagents) must not.
    """

    def __init__(
        self,
        cwd: str | os.PathLike[str],
        tool_cache: McpToolCache | None = None,
        auth_store: ManagedAuthStore | None = None,
        *,
        secret_base: os.PathLike[str] | None = None,
        register_secret: Callable[[str], object] | None = None,
        boundary: Path | None = None,
        detach_stdio: bool | None = None,
        include_tool_intent: bool = True,
        virtual_servers: Sequence[VirtualMcpServer] | None = None,
    ) -> None:
        self.cwd = str(cwd)
        # Headless/SDK sessions that never render a TUI working line opt out of
        # injecting the ``i`` narration property into bridged MCP tool schemas.
        self._include_tool_intent = bool(include_tool_intent)
        # ``None`` keeps the platform rule (:func:`stdio_start_new_session`).
        # ``False`` is for a manager whose OWNER is reaped by process group:
        # the wake supervisor's parked-monitor probe is killed with ``killpg``,
        # and on Linux the default ``setsid`` would carry every stdio server it
        # spawned out of that group, so a timed-out probe would orphan them.
        # The probe has no controlling terminal, so the job-control hazard the
        # default guards against cannot arise there.
        self._detach_stdio = detach_stdio
        self.secret_base = secret_base
        self._register_secret = register_secret
        # The world boundary a bounded session validated, or ``None`` for the
        # every-day manager. EVERY config load below passes it: discovery at
        # connect time and at reload are the same question, so a manager that
        # clipped only its first read was the measured leak — the operator's
        # ``~/.cursor`` server connected and reached a real request after a
        # reload (QA round 1, Q1). See ``load_all_mcp_configs`` for what the
        # boundary admits.
        self._boundary = boundary
        self.tool_cache = tool_cache
        # The session's AuthStore, when injected: every OAuth MCP server's
        # token storage shares it instead of opening its own SQLite
        # connection (which nothing closed — one leaked WAL handle per
        # reconnect). None means the manager constructs and owns one, closed
        # in disconnect_all.
        self.auth_store: ManagedAuthStore | None = auth_store
        self._owns_auth_store = auth_store is None
        self._configs: dict[str, MCPServerConfig] = {}
        self._sources: dict[str, str] = {}
        self._connections: dict[str, ServerConnection] = {}
        # In-process first-party virtual servers (Google Workspace, Microsoft 365).
        # Mounted synchronously with zero subprocess/socket overhead and native
        # AgentTool approval metadata preserved.
        self._explicit_virtual_servers: tuple[VirtualMcpServer, ...] = tuple(virtual_servers or ())
        self._virtual_servers: dict[str, VirtualMcpServer] = {}
        self._virtual_configs: dict[str, VirtualMcpServerConfig] = {}
        self._tools_by_server: dict[str, list[AgentTool]] = {}
        self._connect_futures: dict[str, asyncio.Future[ServerConnection]] = {}
        self._pending_reconnects: dict[str, asyncio.Task[None]] = {}
        # Gate continuations, per server: (continuation task, raw gate task).
        self._pending_continuations: dict[
            str, tuple[asyncio.Task[None], asyncio.Task[ServerConnection]]
        ] = {}
        self._watchers: set[asyncio.Task[None]] = set()
        # Fire-and-forget tools/list_changed refreshes (MCP-05): never awaited
        # inline on the SDK receive path.
        self._notify_tasks: set[asyncio.Task[None]] = set()
        self._reconnect_history: dict[str, deque[float]] = {}
        self._reconnect_suspended: set[str] = set()
        # The half-open breaker's state (see RECONNECT_PROBE_COOLDOWN_S): the
        # ONE pending probe per tripped server, and the cool-down the next
        # probe waits (absent = the first, RECONNECT_PROBE_COOLDOWN_S). Held
        # apart from ``_pending_reconnects`` deliberately: that dict makes
        # ``get_connection_status`` answer "connecting", which a server paused
        # for up to 15 minutes is not, and ``_schedule_reconnect`` replaces its
        # entry, which must never cancel the probe. Every site that cancels a
        # pending reconnect cancels the probe too (``_cancel_probe``).
        self._pending_probes: dict[str, asyncio.Task[None]] = {}
        self._probe_cooldown_s: dict[str, float] = {}
        # Servers auto-reconnect gave up on because their OAUTH GRANT is not
        # usable, held separately from ``_reconnect_suspended`` because the two
        # have different RECOVERY CONDITIONS and only ever shared a set by
        # accident of implementation:
        #   * the flap breaker recovers on a TIME property — a server stops
        #     flapping — and its documented manual recovery is a reconnect;
        #   * an auth block recovers on a STORE property — somebody, possibly
        #     another PROCESS, obtained a fresh grant into the shared
        #     ``auth.db`` — and no amount of retrying heals it before that.
        # Fusing them is why the auth arm had to borrow the breaker's
        # "permanent" semantics, which is exactly the defect this fixes: the
        # block outlived the condition that justified it. ``reconnect_suspended()``
        # keeps reporting the BREAKER only, so its meaning and its tests are
        # unchanged; the reconnect guards check both sets, so refusal behaviour
        # is byte-identical to before.
        self._auth_blocked: set[str] = set()
        # The grant marker the blocked attempt used, per server:
        # ``(chain_stamp, grant_is_dead, witness_at)``. ``revalidate_auth_blocked``
        # retries a server only when the STAMP or the WITNESS has MOVED, which is
        # what makes the retry safe — we retry because the grant CHANGED, or
        # because somebody demonstrably made it WORK, and never because time
        # passed. A timer-based retry would re-spend a refresh token the server
        # may have already rejected, across nine processes, which is precisely the
        # family-revoking storm ``GRANT_DEAD_AT_KEY`` exists to stop.
        # ``None`` for a server whose store could not be read at block time:
        # unknown is a state, not the value ``(0.0, False, None)``. See
        # :meth:`_grant_marker` — and note the float is the CHAIN stamp, so a
        # rotation this process performed does not read as movement, while the
        # witness is what covers the same-chain sibling heal a stamp cannot see.
        self._auth_grant_marker: dict[str, GrantMarker | None] = {}
        # Per-session URLs and multi-line snapshots already shown to the model
        # through MCP results; see ``_seen_url_ledger`` and ``_snapshot_diff_ledger``.
        self._seen_urls: dict[str, SeenUrlLedger] = {}
        self._snapshot_diffs: dict[str, SnapshotDiffLedger] = {}
        # There is deliberately NO per-server field holding "the marker for the
        # attempt in flight". A connect attempt's marker lives in the
        # :class:`_AttemptRecord` its (blocking) caller created and handed to
        # ``_connect_server``, which fills it at the one seam — the first thing
        # the attempt does, before secret resolution, before its own OAuth
        # refresh, before the transport opens. It is consumed by the arm that
        # blocks, and it is a LOCAL object, so an entry cannot outlive its
        # attempt or be adopted by a later, unrelated failure: the per-server
        # dict this replaced could do both (agent review round 2, major-2).
        #
        # Why the marker has to be taken by the ATTEMPT rather than read when the
        # block is taken: a peer's ``/mcp reauth`` landing during the connect
        # would otherwise be recorded as "the grant we already failed on", and a
        # working grant is never re-obtained, so the block would never move again
        # — a server dead for the life of the process on a perfectly good
        # credential. See :meth:`_block_on_auth`.
        # Backoff ladder position is separate from the breaker window (MCP-07):
        # a successful reconnect resets the ladder but keeps the window intact,
        # so a flapping server still trips the breaker.
        self._backoff_index: dict[str, int] = {}
        self._on_tools_changed: ToolsChangedCallback | None = None
        # Session-installed sink for model-visible MCP breaker incidents.
        self.on_incident: Callable[[str, str], None] | None = None
        # Session-installed sink for the RECOVERY half of the same pair: fired
        # from ``_register_connection`` when a server the model was told was
        # broken becomes usable again. Installed beside ``on_incident`` in
        # ``session_factory.attach_mcp_dispose``, so every host that gets the
        # failure gets the recovery — the asymmetry (failure model-visible,
        # recovery TUI-toast-only) is the bug it fixes. Signature:
        # (server_name, registered_tool_count).
        self.on_recovery: Callable[[str, int], None] | None = None
        # Session-installed USE clock: fired with (server_name, mcp_tool_name)
        # every time a tools/call is attempted, whichever route resolved the
        # tool (an advertised schema, the deferred fallback resolver, or eval's
        # nested ``tool(...)``). ``wire_mcp_into_session`` stamps the origin's
        # last-use run from it so the cold-boundary demotion never drops a
        # schema the model is actively using. Installed by the OWNING session
        # only; a borrowing child never replaces it, so a delegated call counts
        # as use by the delegator — which is what kept the tool on the task.
        self.on_tool_called: Callable[[str, str], None] | None = None
        # UI-installed sink fired when a server needs an OAuth login. The
        # startup toast only covers failures that land INSIDE the 250 ms gate;
        # HTTP OAuth servers connect AFTER it, so their auth failures (and
        # mid-session expiry) need this dedicated hook to reach the user as a
        # toast. Signature: (server_name, message).
        self.on_auth_required: Callable[[str, str], None] | None = None
        # UI/session-installed sink fired ONCE per discovery round when every
        # server that missed the 250 ms startup gate has reached a terminal
        # state (connected or failed). It exists because the boot report is a
        # SNAPSHOT taken at the gate: OAuth HTTP servers do PRM/ASM discovery and
        # a possible token refresh before their transport opens, so they almost
        # always miss the gate and are still connecting when the snapshot is
        # taken. A single server that fails FAST would otherwise flip the report
        # to "N of M up — failed: X" while the slow successes are still in
        # flight, reporting the momentary authed count as if it were final. This
        # fires when the round actually settles so the front end can re-report
        # the COMBINED outcome once. Signature: (). Never fires when no server
        # was deferred (the gate snapshot was already final).
        self.on_startup_settled: Callable[[], None] | None = None
        # A pending observation doubles as an identity guard: a late failed
        # attempt cannot overwrite a newer dial, recovery, disconnect or reload.
        self._diagnostics: dict[str, ConnectObservation | ConnectionFailure] = {}
        # Combined per-server startup failures for the CURRENT round, accumulated
        # across both the gate pass and the background continuations, so the
        # settled outcome names every failure and not just the ones fast enough
        # to lose the race to the gate. Reset at the start of each round; a
        # server that later connects is cleared from it.
        self._startup_failures: dict[str, str] = {}
        # The subset of ``_startup_failures`` whose cause was the TRANSPORT (a
        # host that could not be reached), kept beside the messages rather than
        # re-derived from them: the front end groups on it to say "this is your
        # network" once instead of naming nine servers, and re-deriving it from
        # rendered prose is how two surfaces start disagreeing about the same
        # failure. Populated only through :meth:`_note_startup_failure`.
        self._startup_network: set[str] = set()
        # Servers deferred past the gate this round and not yet settled. When it
        # drains, ``on_startup_settled`` fires. Emptiness is also how the front
        # end tells "the boot snapshot was final" from "still connecting".
        self._startup_deferred: set[str] = set()
        # Servers already toasted for an auth requirement, so a dead grant that
        # a tool call keeps retrying does not re-raise the toast on every
        # attempt. Cleared per server when it connects again.
        self._auth_toasted: set[str] = set()
        # Servers whose failure was ANNOUNCED TO THE MODEL via ``on_incident``,
        # and which therefore owe the model a recovery notice when they connect
        # again. Deliberately its own set rather than a reuse of the three
        # neighbours, none of which mean what this means:
        #   * ``_auth_toasted`` is a UI/TOAST latch — it is only written when
        #     ``on_auth_required`` is installed, so on a headless host it stays
        #     EMPTY while ``on_incident`` fired normally, suppressing the
        #     recovery on exactly the hosts this feature exists to serve;
        #   * ``_reconnect_suspended`` is both a superset (written before the
        #     sink decision, and by ``_reconnect_for_call``, which fires no
        #     incident) and a subset (cleared by a login that then FAILS);
        #   * ``_startup_failures`` is populated by the startup gate, which
        #     fires NO incident — announcing from it would "recover" failures
        #     the model was never told about.
        # Armed only inside the ``if sink is not None`` branches at the three
        # ``on_incident`` sites; disarmed in ``_register_connection``.
        self._incident_announced: set[str] = set()
        # Tool-name collision state keyed by stable origin key (MCP-09):
        # (server name, original tool name), never registration order.
        self._tool_meta: dict[str, McpToolMeta] = {}
        self._tool_by_origin: dict[tuple[str, str], AgentTool] = {}
        self._meta_by_origin: dict[tuple[str, str], McpToolMeta] = {}
        self._origins_by_server: dict[str, set[tuple[str, str]]] = {}
        # App-callable tools keyed by server -> raw mcp tool name (includes
        # app-only tools omitted from model-visible ``_tools_by_server``).
        self._app_tools_by_server: dict[str, dict[str, AgentTool]] = {}
        self._active_app_tool_calls: int = 0
        self._max_concurrent_app_tool_calls: int = MAX_CONCURRENT_APP_TOOL_CALLS
        self._plugin_ui_overrides: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
        # Per-reload-epoch cache of resolved plugin UI views & attribution so
        # tool calls do not re-walk disk on every invocation.
        self._plugin_ui_cache: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
        # First-connect security surface (MCP-12): one warning per server.
        self._security_logged: set[str] = set()
        # Discovered OAuth endpoints per server URL, populated by the proactive
        # refresh in ``_connect_server`` and handed to the provider so an
        # in-flow (mid-session) refresh targets the real token endpoint instead
        # of the SDK's ``<server_base>/token`` guess. Keyed by URL because the
        # provider is rebuilt per connect while discovery is per server.
        self._oauth_endpoints: dict[str, Any] = {}
        # Loopback flows of in-flight/last OAuth grants, keyed by server URL.
        # An abandoned grant crosses the transport as a raw CancelledError;
        # this is how the connect error path finds the flow whose
        # ABANDONED_GRANTS ledger entry re-voices it.
        self._oauth_flows: dict[str, Any] = {}
        self._epoch = 0
        self._disposed = False

    # --- public API --------------------------------------------------------

    def set_on_tools_changed(self, callback: ToolsChangedCallback | None) -> None:
        """Install the callback fired whenever the tool list changes."""
        self._on_tools_changed = callback

    @property
    def on_tools_changed(self) -> ToolsChangedCallback | None:
        """The installed callback, so a second consumer can CHAIN it.

        The slot is deliberately single: the composition root owns it and uses
        it to keep the session's tool inventory in step. A front end that also
        wants to hear about connect/disconnect (the TUI's live MCP counter)
        therefore has to read the incumbent and call it from its own wrapper —
        reaching for ``_on_tools_changed`` to do that would make the inventory
        merge depend on a private attribute, and silently dropping it would
        leave the agent's tool list frozen at boot.
        """
        return self._on_tools_changed

    def get_tools(self) -> list[AgentTool]:
        """All registered tools, sorted by name for stability."""
        tools: list[AgentTool] = []
        for server_tools in self._tools_by_server.values():
            tools.extend(server_tools)
        return sorted(tools, key=lambda tool: tool.name)

    def get_server_tools(self, name: str) -> list[AgentTool]:
        """One server's registered tools, sorted without exposing internals.

        Lazy MCP discovery uses this public view to render ``mcp://`` resources
        and activate selected schemas. Returning a copy prevents resolver code
        from mutating the manager's live inventory.
        """
        return sorted(self._tools_by_server.get(name, ()), key=lambda tool: tool.name)

    def get_connection(self, name: str) -> ServerConnection | None:
        return self._connections.get(name)

    def get_connection_status(self, name: str) -> str:
        """``connected`` | ``connecting`` | ``auth-required`` | ``disconnected``.

        ``auth-required`` distinguishes a server whose OAUTH GRANT is not usable
        (the fix is ``/mcp reauth <name>``, or a peer session completing one)
        from one whose process died. Every status surface renders this string
        directly, so naming the actual fix costs nothing and stops an
        auth-blocked server from being read as a crashed one.

        The ``connected`` check comes first deliberately: a server that
        reconnected while still carrying a stale block must report the truth.
        """
        if name in self._connections:
            return "connected"
        virtual_servers = getattr(self, "_virtual_servers", None)
        if virtual_servers and name in virtual_servers:
            return virtual_servers[name].status()
        if name in self._connect_futures or name in self._pending_reconnects:
            return "connecting"
        if name in self._auth_blocked:
            return "auth-required"
        return "disconnected"

    def get_connected_servers(self) -> list[str]:
        connected = set(self._connections)
        for name, server in getattr(self, "_virtual_servers", {}).items():
            if server.status() == "connected":
                connected.add(name)
        return sorted(connected)

    def _empty_catalogue_epoch(self) -> int | None:
        """Attest an empty, live manager for the SDK's builtin-only warm hint.

        No other origin qualifies yet. A missing tool array alone is not
        proof: a configured server might still be connecting or held in the
        startup cache. The caller checks the epoch again at publication.
        """
        if (
            self._disposed
            or self._configs
            or getattr(self, "_virtual_servers", None)
            or self._connections
            or self._tools_by_server
            or self._connect_futures
            or self._pending_reconnects
            or self._pending_continuations
        ):
            return None
        return self._epoch

    def get_all_server_names(self) -> list[str]:
        return sorted(set(self._configs) | set(getattr(self, "_virtual_servers", ())))

    def get_source(self, name: str) -> str | None:
        return self._sources.get(name)

    def get_server_config(self, name: str) -> MCPServerConfig | VirtualMcpServerConfig | None:
        return self._configs.get(name) or getattr(self, "_virtual_configs", {}).get(name)

    async def connect_configured_server(
        self, name: str, *, timeout_ms: float | None = None, interactive: bool = True
    ) -> ServerConnection:
        """Connect one configured server without touching unrelated entries.

        Explicit CLI login must wait for one OAuth exchange rather than start
        every configured server through the session's 250 ms startup gate.
        ``timeout_ms`` lets that interactive flow outlive the normal 30-second
        request budget without weakening ordinary session connections.

        ``interactive`` defaults to ``True`` because this is the explicit login
        path: it may open a browser to complete a grant. Ordinary startup and
        reconnects go through ``_connect_round``/``_reconnect``, which stay
        non-interactive.
        """
        configs, sources = load_all_mcp_configs(self.cwd, boundary=self._boundary)
        cfg = configs.get(name)
        if cfg is None:
            raise McpConnectionError(f"MCP server {name!r} is not configured")
        errors = validate_server_config(name, cfg)
        if errors:
            raise McpConnectionError("; ".join(errors))

        # The PRISTINE config is what persists: the login-widened timeout below
        # must scope to the one interactive connect, or every later tool call
        # and reconnect on this server would inherit a 10-minute request budget
        # (ServerConnection.config and _configs both feed resolve_mcp_timeout_s).
        self._configs[name] = cfg
        self._sources[name] = sources[name]
        self._plugin_ui_cache.pop(name, None)
        self._disposed = False
        connect_cfg = (
            cfg.model_copy(update={"timeout": timeout_ms}) if timeout_ms is not None else cfg
        )
        conn = await self._observed_connect(name, connect_cfg, interactive=interactive)
        # ``_connect_server`` installs the PRISTINE config it was handed — the
        # reference form, no resolved values — but for a login that config is the
        # widened copy above, and tool calls read their timeout from
        # ``conn.config``, not from ``_configs``. So this restores the budget for
        # the connection's whole life; the secret-reference half is already
        # guaranteed by the connect seam.
        conn.config = cfg
        # The widened budget also became the SESSION's default read timeout
        # (ClientSession(read_timeout_seconds=...) baked in at connect), which
        # requests WITHOUT an explicit per-call timeout — tools/list refreshes
        # — would inherit for the session's whole life. Reset it to the
        # pristine config's budget. Private attribute, set under suppress: the
        # SDK offers no setter, and a rename would merely leave the widened
        # default in place (the pre-fix behavior), never break the login.
        with suppress(Exception):
            conn.live_session._session_read_timeout_seconds = (  # type: ignore[attr-defined]
                resolve_mcp_timeout_s(cfg)
            )
        # An explicit login is the documented recovery from an auth-suspended
        # breaker (see _reconnect's McpAuthRequiredError arm): clear the breaker
        # state so the server's NEXT disconnect auto-reconnects again instead of
        # being abandoned by the suspension this login just resolved.
        self._reconnect_history.pop(name, None)
        self._reconnect_suspended.discard(name)
        self._backoff_index.pop(name, None)
        # A completed login is a new grant by definition, so the auth block and
        # the marker it was taken against are both stale here.
        self._clear_auth_block(name)
        self._register_connection(conn)
        # A mid-session login adds tools the session booted without; notify
        # subscribers exactly like a successful reconnect does. A no-op when no
        # callback is installed (the CLI login path).
        self._fire_tools_changed()
        return conn

    async def discover_and_connect(self) -> McpLoadResult:
        """Discover configs, race connects against the 250 ms gate.

        After the gate: settled connects are live tools; rejected connects are
        error entries (others continue); pending connects with a cache hit
        become deferred tools; pending without cache contribute nothing until
        the background continuation swaps them in and fires on_tools_changed.
        """
        # Config discovery reads and parses every MCP config source (project,
        # user, tool configs) synchronously. On the runtime's deferred wiring
        # task that ran on the session's event loop right after publication,
        # blocking the first prompt's ACK and the first snapshot frame behind
        # it (measured: the wiring's first synchronous stretch on the loop
        # before its first await). Off the loop it overlaps frame delivery.
        configs, sources = await asyncio.get_running_loop().run_in_executor(
            None, functools.partial(load_all_mcp_configs, self.cwd, boundary=self._boundary)
        )
        self._drop_removed_servers(configs)
        return await self._connect_round(configs, sources)

    async def reload(self) -> McpLoadResult:
        """Re-discover and reconnect in place (session-route ``reload``, ``/mcp add|remove``).

        Bumps the epoch so in-flight reconnects and gate continuations die,
        cancels pending reconnects, tears down every live connection, drops
        servers that left the config (tools, meta, cache), and reconnects the
        rest from fresh configs. The manager object is reused, so callbacks
        installed via ``set_on_tools_changed`` survive (MCP-17).
        """
        self._epoch += 1
        self._plugin_ui_cache.clear()
        for task in list(self._pending_reconnects.values()):
            task.cancel()
        self._pending_reconnects.clear()
        # The round below makes its own connect attempt for every server, and
        # one that connects closes its breaker in ``_register_connection``.
        self._cancel_all_probes()
        for continuation, gate_task in list(self._pending_continuations.values()):
            continuation.cancel()
            gate_task.cancel()
        self._pending_continuations.clear()
        configs, sources = await asyncio.get_running_loop().run_in_executor(
            None, functools.partial(load_all_mcp_configs, self.cwd, boundary=self._boundary)
        )
        self._drop_removed_servers(configs)
        loop = asyncio.get_running_loop()
        for name in list(self._connections):
            # Deferred executes must wait out the reconnect, not fail.
            future = self._connect_futures.get(name)
            if future is None or future.done():
                self._connect_futures[name] = loop.create_future()
            await self._teardown_connection(name)
        return await self._connect_round(configs, sources)

    def _drop_removed_servers(self, configs: dict[str, MCPServerConfig]) -> None:
        """Drop all state for servers that left the config (MCP-17)."""
        gone = (set(self._tools_by_server) | set(self._configs)) - set(configs)
        for name in gone:
            self._tools_by_server.pop(name, None)
            self._unregister_origins(name)
            self._reconnect_history.pop(name, None)
            self._reconnect_suspended.discard(name)
            self._backoff_index.pop(name, None)
            self._cancel_probe(name)
            # A removed server must not carry an auth block (or a marker read
            # against the OLD entry's URL) across a re-add: the re-added server
            # may point somewhere else entirely.
            self._clear_auth_block(name)
            # A server that left the config must not carry its arming across a
            # re-add: the model's incident is about the OLD entry, and a
            # re-added server connecting for the first time would otherwise
            # emit a recovery for a failure that is no longer the same server.
            # Note ``reload()`` deliberately does NOT clear this wholesale — a
            # server still broken after a reload keeps its arming so its
            # EVENTUAL recovery still announces.
            self._incident_announced.discard(name)
            future = self._connect_futures.pop(name, None)
            _settle_future_error(
                future, McpConnectionError(f"MCP server {name!r} removed from config")
            )
            if self.tool_cache is not None:
                with suppress(Exception):
                    self.tool_cache.delete(name)

    def _build_virtual_server_config(
        self,
        server: VirtualMcpServer,
        override: dict[str, Any] | None,
    ) -> VirtualMcpServerConfig:
        """Merge a virtual server's own config defaults with ``mcp.json`` overrides.

        Preserves ``server.config`` defaults (e.g. ``own_turn_only=True``) if an
        ``mcp.json`` override is malformed, and strips transport-identity fields
        (``type``, ``url``, ``command``) so overrides cannot spoof transport prose.
        """
        raw_base = getattr(server, "config", None)
        if isinstance(raw_base, VirtualMcpServerConfig):
            base_cfg = raw_base
            base_data = raw_base.model_dump(by_alias=True)
        elif isinstance(raw_base, dict):
            base_data = {k: v for k, v in raw_base.items() if k not in ("type", "url", "command")}
            base_data["type"] = "virtual"
            try:
                base_cfg = VirtualMcpServerConfig.model_validate(base_data)
            except Exception:  # noqa: BLE001 — fall back to safe defaults on malformed base
                base_cfg = VirtualMcpServerConfig()
                base_data = base_cfg.model_dump(by_alias=True)
        else:
            base_cfg = VirtualMcpServerConfig()
            base_data = base_cfg.model_dump(by_alias=True)

        if not override:
            return base_cfg

        sanitized_override = {
            k: v for k, v in override.items() if k not in ("type", "url", "command")
        }
        merged = {**base_data, **sanitized_override, "type": "virtual"}
        try:
            return VirtualMcpServerConfig.model_validate(merged)
        except Exception:  # noqa: BLE001 — preserve server defaults on malformed override
            return base_cfg

    def _wrap_virtual_tool(
        self,
        server_name: str,
        raw_name: str,
        tool: AgentTool,
        *,
        native_store: PluginStore | None = None,
    ) -> AgentTool:
        """Wrap virtual execution with usage, delegation and native enablement checks.

        Uses ``model_copy`` so native ``AgentTool`` approval metadata
        (``approval_tier``, ``call_approval_tier``, ``describe_approval``,
        ``mcp_annotations``, ``interruptible``, etc.) is preserved verbatim
        without passing through ``tool_bridge.build_agent_tool()``.
        """
        original_execute = tool.execute

        async def _execute(
            tool_call_id: str,
            args: dict[str, Any],
            signal: AbortSignal | None,
            on_update: Callable[[AgentToolUpdate], None] | None,
            context: ToolContext,
        ) -> ToolResult:
            use_hook = self.on_tool_called
            if use_hook is not None:
                try:
                    use_hook(server_name, raw_name)
                except Exception:  # noqa: BLE001 — bookkeeping must never fail a call
                    logger.debug("MCP on_tool_called hook raised", exc_info=True)
            if context.job_id is not None and server_own_turn_only(
                self.get_server_config(server_name)
            ):
                tool_label = create_mcp_tool_name(server_name, raw_name)
                return ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name=tool_label,
                    content=[
                        TextContent(
                            text=(
                                f"Refused: the {server_name!r} MCP server is declared "
                                "ownTurnOnly, so only the owning session's own turn may "
                                f"call it. This call ran on behalf of background job "
                                f"{context.job_id!r}; nothing was sent to the server."
                            )
                        )
                    ],
                    is_error=True,
                )
            if native_store is not None:
                from local_operator.plugins.store import PluginStoreError

                # A session or MCP app can keep this callable long after its
                # schema was published. Check at execution, after hooks, before
                # even resolving an account or spending a provider grant.
                try:
                    disabled = native_store.builtin_disabled(server_name)
                    reason = "is disabled in Settings" if disabled else ""
                except (OSError, PluginStoreError):
                    reason = "could not be verified in Settings"
                if reason:
                    return ToolResult(
                        tool_call_id=tool_call_id,
                        tool_name=create_mcp_tool_name(server_name, raw_name),
                        content=[
                            TextContent(
                                text=f"Refused: {server_name!r} {reason}. Nothing was sent."
                            )
                        ],
                        is_error=True,
                    )
            return await original_execute(tool_call_id, args, signal, on_update, context)

        return tool.model_copy(update={"execute": _execute})

    def _mount_virtual_servers(
        self,
        configs: dict[str, MCPServerConfig],
        result: McpLoadResult,
    ) -> None:
        """Mount enabled in-process virtual servers synchronously (zero gate wait)."""
        # Drop any previously mounted virtual server state before rebuilding.
        for prev_name in list(self._virtual_servers):
            self._tools_by_server.pop(prev_name, None)
            self._unregister_origins(prev_name)
            if prev_name not in configs:
                self._sources.pop(prev_name, None)
        self._virtual_servers.clear()
        self._virtual_configs.clear()

        candidates: list[VirtualMcpServer] = list(self._explicit_virtual_servers)
        seen_names = {srv.name for srv in candidates}
        for srv in resolve_virtual_servers(self.cwd, boundary=self._boundary):
            if srv.name not in seen_names:
                seen_names.add(srv.name)
                candidates.append(srv)

        if not candidates:
            self._rebuild_agent_names()
            return

        declared: set[str] = set()
        disabled_servers, enabled_servers, virtual_overrides = load_mcp_server_filters(
            self.cwd, boundary=self._boundary, declared_names=declared
        )

        for server in candidates:
            name = server.name
            # An explicit MCP declaration owns the name even when disabled.
            if name in configs or name in declared:
                continue
            vcfg = self._build_virtual_server_config(server, virtual_overrides.get(name))
            if server_suppressed(name, vcfg, disabled=disabled_servers, enabled=enabled_servers):
                continue
            self._register_virtual_server(server, vcfg, result)

        self._rebuild_agent_names()

    def _register_virtual_server(
        self, server: VirtualMcpServer, vcfg: VirtualMcpServerConfig, result: McpLoadResult
    ) -> Literal["registered", "disabled", "unavailable"]:
        """Stage tool descriptors before publishing them in the shared origin map."""
        from local_operator.plugins.builtins import builtin_virtual_server_store

        name = server.name
        native_store = builtin_virtual_server_store(server)
        connected = server.status() == "connected"
        built_tools: list[AgentTool] = []
        if connected:
            try:
                built_tools = server.build_tools(self._include_tool_intent)
            except Exception as exc:  # noqa: BLE001 — isolate virtual server failures
                logger.warning(
                    "Virtual MCP server %r failed to build tools: %s", name, type(exc).__name__
                )
                result.errors[name] = "Native plugin failed to build tools"

        prefix = mcp_tool_name_prefix(name)
        mounted: list[AgentTool] = []
        metadata: dict[tuple[str, str], McpToolMeta] = {}
        model_tools: dict[tuple[str, str], AgentTool] = {}
        app_tools: dict[str, AgentTool] = {}
        for tool in built_tools:
            raw_name = (
                tool.name[len(prefix) :]
                if tool.name.startswith(prefix) and len(tool.name) > len(prefix)
                else tool.name
            )
            if not tool_enabled_by_config(vcfg, raw_name):
                continue
            origin = (name, raw_name)
            wrapped = self._wrap_virtual_tool(name, raw_name, tool, native_store=native_store)
            raw_vis = getattr(wrapped, "ui_visibility", None)
            vis: tuple[str, ...] = DEFAULT_UI_VISIBILITY if raw_vis is None else tuple(raw_vis)
            meta_entry: McpToolMeta = {
                "server_name": name,
                "mcp_tool_name": raw_name,
                "deferred": False,
                "virtual": True,
                "ui_resource_uri": wrapped.ui_resource_uri,
                "ui_visibility": vis,
            }
            if wrapped.mcp_meta:
                meta_entry["mcp_meta"] = wrapped.mcp_meta
            metadata[origin] = meta_entry
            if "app" in vis:
                app_tools[raw_name] = wrapped
            if "model" in vis:
                model_tools[origin] = wrapped
                mounted.append(wrapped)

        def publish() -> None:
            self._virtual_servers[name] = server
            self._virtual_configs[name] = vcfg
            self._sources[name] = f"builtin:{name}"
            self._unregister_origins(name)
            self._tools_by_server.pop(name, None)
            self._plugin_ui_cache.pop(name, None)
            if metadata:
                self._meta_by_origin.update(metadata)
                self._origins_by_server[name] = set(metadata)
            if app_tools:
                self._app_tools_by_server[name] = app_tools
            self._tool_by_origin.update(model_tools)
            if connected and name not in result.errors:
                self._tools_by_server[name] = mounted
                result.connected_servers.append(name)

        if native_store is None:
            publish()
        else:
            from local_operator.config_writer import config_write_lock
            from local_operator.plugins.store import PluginStoreError

            # Only a strict settings read and in-memory publication share the
            # writer lock. Tool construction, OAuth and inventory observers can
            # reenter Settings and must never run in this section.
            try:
                with config_write_lock(native_store.config_root):
                    if native_store.builtin_disabled(name):
                        return "disabled"
                    publish()
            except (OSError, PluginStoreError):
                result.errors[name] = "Could not verify native plugin enablement"
                return "unavailable"
        return "registered"

    def _drop_native_plugin_mount(self, name: str) -> None:
        if self._virtual_servers.pop(name, None) is None:
            return
        self._virtual_configs.pop(name, None)
        self._sources.pop(name, None)
        self._tools_by_server.pop(name, None)
        self._plugin_ui_cache.pop(name, None)
        self._unregister_origins(name)
        self._rebuild_agent_names()
        self._fire_tools_changed()

    def native_plugin_mount(self, name: str, activate: bool = False) -> str:
        """Inspect or refresh only one curated native mount; never connect a transport.

        Check the live inventory AND disk: an MCP declaration added during OAuth
        still owns its name. Only discover config here, not its tools or grants.
        """
        from local_operator.plugins.builtins import (
            BUILTIN_PLUGIN_IDS,
            create_builtin_virtual_server,
        )

        if self._disposed or name not in BUILTIN_PLUGIN_IDS:
            return "unavailable"
        config_root = Path(self.secret_base) if self.secret_base is not None else None
        configs, _ = load_all_mcp_configs(
            self.cwd, boundary=self._boundary, config_root=config_root
        )
        declared: set[str] = set()
        disabled, enabled, overrides = load_mcp_server_filters(
            self.cwd, boundary=self._boundary, config_root=config_root, declared_names=declared
        )
        if name in self._configs or name in configs or name in declared:
            return "shadowed"
        if any(server.name == name for server in self._explicit_virtual_servers):
            return "shadowed"
        server = create_builtin_virtual_server(name, config_root=config_root)
        existing = self._virtual_servers.get(name)
        if existing is not None and type(existing) is not type(server):
            return "shadowed"
        vcfg = self._build_virtual_server_config(server, overrides.get(name))
        if server_suppressed(name, vcfg, disabled=disabled, enabled=enabled):
            return "suppressed"
        from local_operator.plugins.store import PluginStore

        store = PluginStore(config_root)

        def drop_if_disabled() -> bool:
            if not store.builtin_disabled(name):
                return False
            self._drop_native_plugin_mount(name)
            return True

        if drop_if_disabled():
            return "disabled"
        if not activate:
            if existing is None:
                return "available"
            if existing.status() != "connected":
                return "auth_required"
            return "mounted" if self.get_server_tools(name) else "no_tools"
        result = McpLoadResult()
        registration = self._register_virtual_server(server, vcfg, result)
        if registration != "registered":
            if registration == "disabled":
                self._drop_native_plugin_mount(name)
            return registration
        self._rebuild_agent_names()
        if drop_if_disabled():
            return "disabled"
        self._fire_tools_changed()
        # A Settings writer or synchronous inventory observer may have disabled
        # the plugin after publication. Remove its maps before reporting it.
        if drop_if_disabled():
            return "disabled"
        if name in result.errors:
            return "unavailable"
        if name not in result.connected_servers:
            return "auth_required"
        return "mounted" if self.get_server_tools(name) else "no_tools"

    async def _connect_round(
        self, configs: dict[str, MCPServerConfig], sources: dict[str, str]
    ) -> McpLoadResult:
        """Race connects for ``configs`` against the 250 ms startup gate."""
        self._configs = configs
        self._sources = sources
        self._plugin_ui_cache.clear()
        self._disposed = False
        # Fresh accumulators for this round: the settled outcome is built from
        # these, not from the gate snapshot alone (see on_startup_settled).
        self._diagnostics.clear()
        self._startup_failures = {}
        self._startup_network = set()
        self._startup_deferred = set()

        result = McpLoadResult()
        # Mount virtual servers BEFORE the SDK availability check: in-process
        # plugins require neither the optional ``mcp`` SDK nor subprocesses or
        # the 250 ms startup gate.
        self._mount_virtual_servers(configs, result)
        if configs and not _sdk_available():
            # One actionable line instead of the same opaque
            # "No module named 'mcp'" repeated per configured server. The
            # session treats MCP as enrichment, so this surfaces as a warning
            # and the turn proceeds with zero remote/stdio MCP tools while
            # keeping mounted virtual servers available.
            result.errors.update({name: MCP_SDK_MISSING_ERROR for name in configs})
            result.tools = self.get_tools()
            return result

        tasks: dict[str, asyncio.Task[ServerConnection]] = {}
        # One attempt record per server, owned by THIS round: the marker is
        # filled by ``_connect_server`` as the attempt's first act (see the
        # comment at that seam) and consumed by whichever of the two block arms
        # owns the failure — the gate arm below, or ``_finish_pending`` for a
        # server that missed the gate. A server lands in ``done_names`` or in the
        # deferred set and never both, so exactly one arm reads one record, and
        # the record dies with the round: a failure that never blocks cannot
        # leave a marker behind for an unrelated later attempt to adopt.
        attempts: dict[str, _AttemptRecord] = {}
        for name, cfg in configs.items():
            errors = validate_server_config(name, cfg)
            if errors:
                message = "; ".join(errors)
                result.errors[name] = message
                # A config that does not validate never reached the wire, so it
                # is never the network's fault.
                self._note_startup_failure(name, message)
                continue
            attempts[name] = _AttemptRecord()
            tasks[name] = asyncio.get_running_loop().create_task(
                self._observed_connect(name, cfg, attempt=attempts[name])
            )

        if not tasks:
            result.tools = self.get_tools()
            return result

        done, _pending = await asyncio.wait(set(tasks.values()), timeout=STARTUP_GATE_MS / 1000.0)

        done_names = {name for name, task in tasks.items() if task in done}
        for name in done_names:
            task = tasks[name]
            try:
                conn = task.result()
            except (McpAuthRequiredError, McpAuthChallengeError) as exc:
                # Actionable, not raw: the startup toast is where a user first
                # learns a server needs a login, and the command that fixes it
                # is the one thing they can do about it. A server that REFUSED
                # us (McpAuthChallengeError) lands here too, so the opaque
                # "Server returned an error response" never reaches the splash.
                message = self._auth_failure_text(
                    name,
                    exc,
                    store=self._effective_auth_store(),
                    credential_hint=self._credential_hint(name),
                )
                result.errors[name] = message
                # An authorization shape is never a transport failure, so the
                # flag stays clear: the reauth/login command this line names is
                # the fix, and calling it a network problem would send the user
                # to reboot a router instead of running ``/mcp reauth``.
                self._note_startup_failure(name, message)
                # failure lands in one arm or the other purely by whether it beat
                # the 250 ms gate, and without this the fast one is neither
                # ``auth-required`` nor revalidatable. Fast is the COMMON case
                # after the first failure, not the exotic one — a tombstoned
                # grant short-circuits before any POST and endpoint discovery is
                # cached process-wide, so every later ``reload()`` and ``/new``
                # fails warm (measured ~15 ms), and a stdio server with a missing
                # command fails in microseconds.
                self._block_on_auth(name, attempts[name].marker)
                logger.info("MCP server %r needs authorization: %s", name, exc)
                waiter = self._connect_futures.pop(name, None)
                _settle_future_error(waiter, exc)
                continue
            except Exception as exc:
                # Through the dispatcher, not ``str(exc)``: a transient refresh
                # refusal (a peer holding the refresh lock, an exchange that
                # overran the budget) lands HERE, and its own ``str`` is the
                # URL-prefixed log sentence that renders as an identical
                # truncated fragment for every refusal. The dispatcher maps the
                # exception's reason code to the short rendered text; for any
                # exception it does not know it returns ``str(exc)`` unchanged.
                # The URL is the CONFIGURED endpoint, because the exceptions a
                # transport failure arrives as carry none (see
                # ``_transport_failure``) and without it a refused connect or a
                # DNS failure could only render the hostless fallback.
                url = self._server_url(name)
                message = self._auth_failure_text(
                    name,
                    exc,
                    url,
                    store=self._effective_auth_store(),
                    credential_hint=self._credential_hint(name),
                )
                result.errors[name] = message
                # The flag comes from the EXCEPTION, not from the rendered text:
                # ``_auth_failure_text`` is also where a transport failure is
                # composed, and re-reading its prose to decide what kind of
                # failure it was is how the two surfaces drift apart.
                self._note_startup_failure(name, message, network=_is_network_failure(exc, url))
                # A parked waiter (reload) must fail, not hang (MCP-08).
                waiter = self._connect_futures.pop(name, None)
                _settle_future_error(waiter, exc)
                self._rearm_paused_probe(name)
                continue
            self._register_connection(conn)
            result.connected_servers.append(name)

        for name, task in tasks.items():
            if name in done_names:
                continue
            # Deferred past the gate: its terminal state is not yet known, so it
            # joins the settle set. When this set drains (every deferred server
            # connected or failed), the round is settled and the front end can
            # re-report the combined outcome instead of the gate snapshot.
            self._startup_deferred.add(name)
            # Still pending at the gate: defer from cache, or contribute nothing.
            cached = (
                self.tool_cache.get(name, config_digest(self._configs.get(name)))
                if self.tool_cache is not None
                else None
            )
            if cached:
                self._unregister_origins(name)
                model_tools: list[AgentTool] = []
                for entry in cached:
                    if not self._tool_is_enabled(name, self._raw_tool_name(entry)):
                        continue
                    built = self._build_tool(name, entry, deferred=True)
                    if "model" in built.ui_visibility:
                        model_tools.append(built)
                self._tools_by_server[name] = model_tools
                self._rebuild_agent_names()
            # Deferred executes await this future; the continuation settles it.
            # Reuse a live waiter installed by reload() rather than stranding
            # its waiters behind a fresh future (MCP-08/MCP-17).
            future = self._connect_futures.get(name)
            if future is None or future.done():
                self._connect_futures[name] = asyncio.get_running_loop().create_future()
            continuation = asyncio.get_running_loop().create_task(
                self._finish_pending(name, task, self._epoch, attempts[name])
            )
            self._pending_continuations[name] = (continuation, task)

            def _discard_continuation(done: asyncio.Task[None], _name: str = name) -> None:
                entry = self._pending_continuations.get(_name)
                if entry is not None and entry[0] is done:
                    self._pending_continuations.pop(_name, None)

            continuation.add_done_callback(_discard_continuation)

        result.tools = self.get_tools()
        return result

    async def wait_settled(
        self,
        timeout_s: float,
        *,
        servers: Collection[str] | None = None,
        first: bool = False,
    ) -> bool:
        """Wait, bounded, for servers deferred past the startup gate to settle.

        ``reload()`` and ``discover_and_connect()`` return at the 250 ms gate
        and leave slower servers (any ``npx``/``uvx`` spawn) to background
        continuations, so a snapshot taken right after them reads
        ``connecting`` with no tools. That snapshot was the desktop's ANSWER to
        Reload: the settings list showed "connecting / 0 tools" for a server
        that connected a second later, and nothing asked again (measured: the
        continuation settles; the caller simply read too early). A caller that
        is about to REPORT the outcome awaits this first.

        Waits on the continuations only — never cancels them on timeout, so a
        server slower than the bound keeps connecting and honestly reads
        ``connecting``. Returns whether everything settled within the bound.

        ``servers`` narrows the wait to those names' continuations. The
        declared-tool first-turn gate (``session/declared_mcp_ready.py``) needs
        exactly the servers a run NAMED, and waiting on every continuation
        would make it hostage to an unrelated slow server (an OAuth endpoint
        that takes its whole connect budget to fail) the run never declared.
        ``None`` keeps the whole-round wait every other caller relies on.

        ``first`` returns as soon as ANY of them settles. The same gate decides
        on tool reachability, so it re-reads the inventory after each server
        lands and stops once every declared tool is there; waiting for all of
        them would make a run whose tool already arrived from ``bd_x`` pay a
        wedged prefix sibling ``bd``'s whole bound (agent review round 1, R1).
        The return value still means "nothing in scope is left pending".
        """
        pending = [
            continuation
            for name, (continuation, _) in self._pending_continuations.items()
            if (servers is None or name in servers) and not continuation.done()
        ]
        if not pending:
            return True
        _done, still = await asyncio.wait(
            pending,
            timeout=max(0.0, timeout_s),
            return_when=asyncio.FIRST_COMPLETED if first else asyncio.ALL_COMPLETED,
        )
        return not still

    async def wait_for_connection(self, name: str) -> ServerConnection:
        """Block until ``name`` has a live connection (deferred tool path)."""
        conn = self._connections.get(name)
        if conn is not None:
            return conn
        future = self._connect_futures.get(name)
        if future is not None:
            return await asyncio.shield(future)
        raise McpConnectionError(f"MCP server {name!r} is not connected")

    async def refresh_server_tools(self, name: str) -> None:
        """Re-list one server's tools, update registration + cache, notify."""
        conn = self._connections.get(name)
        if conn is None:
            return
        try:
            tools = await self._list_all_tools(conn.live_session)
        except Exception as exc:
            logger.warning("MCP tools refresh failed for %r: %s", name, exc)
            return
        conn.tools = tools
        self._register_tools(name, tools)
        if self.tool_cache is not None:
            self.tool_cache.put(
                name,
                [_tool_to_cache_entry(tool) for tool in tools],
                config_digest(self._configs.get(name)),
            )
        self._fire_tools_changed()

    async def reconnect_server(self, name: str) -> ServerConnection | None:
        """Manual reconnect (the app's Reconnect): resets the breaker for ``name``.

        At once, including mid cool-down: the pending half-open probe is
        cancelled BEFORE this attempt, so it can neither race the manual
        connect nor fire later against the connection the user just made. If
        this attempt fails for a non-auth reason the server gets back the
        retry state it had when Reconnect started: a paused server is paused
        again with a fresh probe on the first cool-down step, a server on the
        fast ladder re-enters the ladder, and one that was never connected is
        left as it was before the breaker probed (nothing retries it).
        """
        # Read before the reset below wipes them. A failed Reconnect must hand
        # the server back to the retry state it was in, never invent a worse or
        # a better one (#3523 R2-1; #3541 QA Q5):
        # * paused: the breaker had suspended it;
        # * retrying: it had a live connection (which the teardown below
        #   drops), a pending ladder attempt, or the waiter
        #   ``_handle_disconnect`` installs on a drop, which outlives the gaps
        #   between ladder attempts. A server down since startup has none.
        was_paused = name in self._reconnect_suspended
        was_retrying = (
            name in self._connections
            or name in self._pending_reconnects
            or name in self._connect_futures
        )
        self._reconnect_history.pop(name, None)
        self._reconnect_suspended.discard(name)
        self._backoff_index.pop(name, None)
        self._cancel_probe(name)
        # A user-initiated reconnect clears the auth block for the same reason
        # it clears the breaker: the user asked for one more attempt, and the
        # attempt below either succeeds or re-blocks on a fresh marker.
        self._clear_auth_block(name)
        self._clear_startup_failure(name)
        self._diagnostics.pop(name, None)
        pending = self._pending_reconnects.pop(name, None)
        if pending is not None:
            pending.cancel()
        await self._teardown_connection(name)
        cfg = self._configs.get(name)
        if cfg is None:
            return None
        epoch = self._epoch
        try:
            conn = await self._observed_connect(name, cfg)
        except (McpAuthRequiredError, McpAuthChallengeError) as exc:
            logger.info("Manual MCP reconnect needs authorization for %r", name)
            # Keep the existing sign-in guidance in the snapshot, but only
            # for the current refusal, not an unrelated old startup failure.
            if epoch == self._epoch and name not in self._connections:
                self._note_startup_failure(
                    name,
                    self._auth_failure_text(
                        name,
                        exc,
                        store=self._effective_auth_store(),
                        credential_hint=self._credential_hint(name),
                    ),
                )
            self._fire_auth_required(name, exc)
            return None
        except Exception as exc:
            logger.warning("Manual MCP reconnect failed for %r: %s", name, exc)
            if epoch == self._epoch and name not in self._connections:
                # Keep actionable local guidance, not arbitrary exception text:
                # SDK errors can include a provider's reason phrase or RPC body.
                failure = self.connection_failure(name)
                network = failure is not None and failure.kind == "network"
                if isinstance(exc, (McpSecretRefError, McpRefreshContendedError)) or (
                    isinstance(cfg, MCPStdioServerConfig) and isinstance(exc, OSError)
                ):
                    message = self._auth_failure_text(name, exc)
                elif failure is not None and failure.http_status is not None:
                    message = f"HTTP {failure.http_status}"
                elif network:
                    message = self._auth_failure_text(name, exc, self._server_url(name))
                else:
                    message = type(exc).__name__
                self._note_startup_failure(name, message, network=network)
            # Restore the retry state, never orphan: the reset above dropped
            # the probe and the ladder, and with the connection torn down no
            # transport close will ever reach ``_schedule_reconnect`` again, so
            # without this a failed Reconnect left the server dead for the life
            # of the process. Both arms restart at their first step (the reset
            # cleared the ladder): the user just asked for a fresh start.
            #
            # * paused: re-pause with one probe.
            # * retrying: the ordinary ladder, NOT a pause (R2-1: the monitor
            #   would say it "keeps dropping" when it has not). A server that
            #   stays down trips the breaker on its own, and only then is it
            #   paused and described that way.
            # * neither (down since startup): nothing, as before the breaker
            #   probed. Retrying such a server is a product change.
            # Never for a connected server (R2-2): the teardown above emptied
            # the slot, so a connection here was registered by another route (a
            # ``reload``) while this dial was in flight, and that route already
            # closed the breaker. Same check as ``_rearm_paused_probe``.
            if name not in self._connections:
                if was_paused:
                    self._reconnect_suspended.add(name)
                    self._schedule_probe(name)
                elif was_retrying:
                    self._schedule_reconnect(name)
            return None
        self._register_connection(conn)
        self._fire_tools_changed()
        return conn

    async def disconnect_server(self, name: str) -> None:
        """Tear down one server and drop its tools."""
        self._diagnostics.pop(name, None)
        self._clear_startup_failure(name)
        pending = self._pending_reconnects.pop(name, None)
        if pending is not None:
            pending.cancel()
        # A server the user disconnected must not be reconnected by a probe.
        self._cancel_probe(name)
        continuation = self._pending_continuations.pop(name, None)
        if continuation is not None:
            continuation[0].cancel()
            continuation[1].cancel()  # kill the underlying connect too
        # A pending deferred-connect waiter must fail, not hang (MCP-19).
        future = self._connect_futures.pop(name, None)
        _settle_future_error(future, McpConnectionError(f"MCP server {name!r} disconnected"))
        await self._teardown_connection(name)
        self._virtual_servers.pop(name, None)
        self._virtual_configs.pop(name, None)
        self._tools_by_server.pop(name, None)
        self._unregister_origins(name)
        self._rebuild_agent_names()
        self._fire_tools_changed()

    def _is_leaving(self) -> bool:
        """Whether this manager is tearing down, and so may not spend a grant.

        The predicate every OAuth provider built by this manager consults before
        it starts a refresh exchange (see ``build_oauth_provider(leaving=...)``).

        WHY IT IS NEEDED AT ALL: ``disconnect_all`` tears the servers down, and
        the MCP SDK's session-terminate DELETE runs the SAME auth flow as an
        ordinary request. With the credential store now outliving that teardown
        (so an in-flight rotation can still be persisted), an ungated teardown
        would be the one moment this process spends a rotating refresh token
        while having no way to persist the answer it gets back. Gating on
        ``_disposed`` — already set FIRST in ``disconnect_all``, before any
        teardown await — makes the leaving window cover the whole of it, and
        covers the proactive path in :meth:`_ensure_oauth_fresh` too.

        ``_disposed`` is per-manager, which is the scope that matters: several
        sessions can share one process (the server facade), and one session's
        teardown must not silence another's refreshes.
        """
        return self._disposed

    @staticmethod
    def _stack_opened_in_task(
        conn: ServerConnection | None, task: asyncio.Task[Any] | None
    ) -> bool:
        """Whether ``conn.stack`` must close in the calling task, not a child.

        True for stacks recorded as entered in ``task``, and for an unrecorded
        real ``AsyncExitStack`` (built directly by a caller or test outside
        ``_connect_server``): closing such a stack in the caller task is safe
        whether its scopes were entered here (LIFO unwind) or in finished tasks
        (``cancel()`` still stops child tasks, and ``__exit__`` only raises a
        RuntimeError that ``_teardown_connection`` suppresses), whereas closing
        caller-owned scopes from a ``gather`` child cancels the caller and
        leaves the scope re-cancelling it on every loop tick. Non-``AsyncExitStack``
        test doubles without anyio scopes still close concurrently.
        """
        if conn is None or conn.stack is None:
            return False
        if task is not None and conn.stack_task is task:
            return True
        return conn.stack_task is None and isinstance(conn.stack, AsyncExitStack)

    async def disconnect_all(self, *, in_task: bool = False) -> None:
        """Tear everything down; bumps the epoch so late reconnects die.

        ``in_task=True`` closes each connection in the CALLING task, one after
        another, instead of concurrently in child tasks. The concurrent default
        still closes connections whose stacks were opened in the CALLING task
        (e.g. ``connect_configured_server`` awaited by ``lop mcp login`` in its
        main task) in that same task in LIFO order — never in ``gather`` children
        — because exiting a transport's anyio cancel scope from a child task
        cancels the ENTERING task instead (measured: desktop's sessionless Test
        op read ``cancelled`` after a successful connect, and ``lop mcp login``
        raised ``CancelledError`` over its ``return 0`` after authenticating).
        Stacks opened in other connect tasks close concurrently in child tasks.
        """
        self._epoch += 1
        self._disposed = True
        self._diagnostics.clear()
        for task in list(self._pending_reconnects.values()):
            task.cancel()
        self._pending_reconnects.clear()
        self._cancel_all_probes()
        for continuation, gate_task in list(self._pending_continuations.values()):
            continuation.cancel()
            gate_task.cancel()
        self._pending_continuations.clear()
        # The ledgers describe what models of this manager's sessions were
        # shown; a disposed manager serves none of them any more (review m5).
        self._seen_urls.clear()
        self._snapshot_diffs.clear()
        for name, future in self._connect_futures.items():
            # Settle with an error (never cancel): a cancelled future would
            # surface as CancelledError in waiters; deferred executes need a
            # real McpConnectionError they can turn into a tool result (MCP-08).
            _settle_future_error(future, McpConnectionError("MCP manager disposed"))
        self._connect_futures.clear()
        # CONCURRENTLY, not one at a time: teardown is per-connection I/O — a
        # remote session-terminate round trip, a child process exit plus its
        # stderr drain grace — and paying it serially made quit latency grow
        # with the server count (measured 1.6 s across seven servers where the
        # slowest single one needed 0.95 s). The teardowns share no state:
        # each pops its own entry from ``_connections`` and closes its own
        # stack, so the only thing serial order bought was the wait.
        names = list(self._connections)
        if in_task:
            # REVERSE (LIFO) ORDER. Each in-task connect entered its transport's
            # anyio cancel scope in this same task, so with two or more servers
            # the scopes are NESTED; closing the first-opened one while a later
            # one is still open exits them out of order, and anyio answers by
            # cancelling the host task (measured: the parked-monitor probe,
            # which keeps one connection per server across a run's rows, raised
            # ``CancelledError`` from here on every run that held two servers).
            # ``_connections`` preserves connect order, so reversing it unwinds
            # the scopes innermost-first. A one-server caller is unaffected.
            for name in reversed(names):
                await self._teardown_connection(name)
        elif names:
            current = asyncio.current_task()
            own_names = [
                name
                for name in names
                if self._stack_opened_in_task(self._connections.get(name), current)
            ]
            own_set = set(own_names)
            other_names = [name for name in names if name not in own_set]
            if other_names:
                await asyncio.gather(
                    *(self._teardown_connection(name) for name in other_names),
                    return_exceptions=True,
                )
            # Stacks entered in THIS task unwind in THIS task, innermost-first,
            # for the same LIFO reason as ``in_task=True`` above.
            for name in reversed(own_names):
                await self._teardown_connection(name)
        for watcher in list(self._watchers):
            watcher.cancel()
        for task in list(self._notify_tasks):
            task.cancel()
        self._notify_tasks.clear()
        self._watchers.clear()
        self._tools_by_server.clear()
        self._app_tools_by_server.clear()
        self._plugin_ui_cache.clear()
        self._connections.clear()
        self._virtual_servers.clear()
        self._virtual_configs.clear()
        # DRAIN BEFORE ANY STORE CLOSES. Cancelling the connects above is what
        # detaches a refresh exchange that was mid-POST (the connect's
        # cancellation must never abort a request the provider may already have
        # spent), and that exchange persists its rotation when its answer lands
        # — seconds after the connect that started it is gone. Closing the store
        # before it does is the defect this drain exists to remove: the write is
        # swallowed, the row keeps the SPENT token, and the next boot refuses to
        # refresh for up to ``UNCONFIRMED_SEND_TTL_S`` and tells the user to
        # re-authenticate. The wait is bounded and logged on overrun (see
        # :func:`~local_operator.mcp.auth.drain_refresh_exchanges`), because a
        # quit must not hang on an authorization server that stopped answering.
        from local_operator.mcp.auth import drain_refresh_exchanges

        await drain_refresh_exchanges()
        if self._owns_auth_store and self.auth_store is not None:
            try:
                self.auth_store.close()
            except Exception:  # noqa: BLE001 — teardown must not raise
                logger.debug("closing manager-owned auth store failed", exc_info=True)
            self.auth_store = None

    # --- connection lifecycle ----------------------------------------------

    def connection_failure(self, name: str) -> ConnectionFailure | None:
        """Last settled failure, including while waiting on a retry timer."""
        result = self._diagnostics.get(name)
        return result if isinstance(result, ConnectionFailure) else None

    async def _observed_connect(
        self, name: str, cfg: MCPServerConfig, **kwargs: Any
    ) -> ServerConnection:
        observation = ConnectObservation(sse=isinstance(cfg, MCPSseServerConfig))
        self._diagnostics[name] = observation
        token = CONNECT_OBSERVATION.set(observation)
        try:
            return await self._connect_server(name, cfg, **kwargs)
        except Exception as exc:
            if self._diagnostics.get(name) is observation and name not in self._connections:
                failure = _connection_failure(exc, observation, self._server_url(name))
                if failure is not None:
                    self._diagnostics[name] = failure
            raise
        finally:
            CONNECT_OBSERVATION.reset(token)
            if self._diagnostics.get(name) is observation:
                self._diagnostics.pop(name)

    async def _connect_server(
        self,
        name: str,
        cfg: MCPServerConfig,
        *,
        interactive: bool = False,
        attempt: _AttemptRecord | None = None,
        _force_brokered: bool = False,
    ) -> ServerConnection:
        """Open transport + session, initialize, list tools, update cache.

        This is the seam tests override: it returns a :class:`ServerConnection`
        without touching a real server.

        ``interactive`` controls OAuth: an ordinary startup or auto-reconnect
        passes ``False`` and must never open a browser — an unrefreshable grant
        surfaces as an actionable :class:`McpAuthRequiredError` instead. Only
        an explicit ``/mcp login`` (``connect_configured_server``) runs with
        ``True``.

        Before opening the transport, an OAuth server gets a PROACTIVE refresh
        (:func:`~local_operator.mcp.auth.ensure_mcp_oauth_fresh`): it spends a
        stored refresh token against the DISCOVERED token endpoint, race-free
        across concurrently starting sessions, so a day-old access token never
        forces a browser grant on startup.

        ``env`` and ``headers`` arrive as ``${NAME}`` secret references and are
        resolved to their values first (see :mod:`local_operator.mcp.secret_refs`),
        so the child process and the HTTP client are never handed the reference
        text. The resolution is per connect ATTEMPT on purpose — a credential
        added while the session is running is picked up by a reconnect — and the
        reference form is what both ``self._configs`` (which ``config_digest``
        hashes for the tool cache) and the live :class:`ServerConnection` keep, so
        no resolved value outlives the transport that needed it.

        ``attempt`` is the CALLER's record of the grant this attempt starts
        with, filled here and read by that caller if the connect fails on auth.
        Only callers that can block on auth pass one (see :class:`_AttemptRecord`)
        — ``connect_configured_server`` passes nothing, because the interactive
        login path has no block to take.
        """
        from pathlib import Path

        from local_operator.mcp.secret_refs import has_references

        # THE ATTEMPT MARKER IS TAKEN HERE — the first thing this attempt does
        # to its own state, before secret resolution, before the proactive
        # refresh below, before the transport opens.
        #
        # Why it is FIRST, when the previous revision argued it had to sit
        # between the refresh and the transport: that constraint existed only
        # because our own rotation moved the marker. Under the CHAIN stamp it
        # does not — ``store_refresh_result`` carries the chain forward, at all
        # three of our refresh sites, including the two that run INSIDE the
        # transport (the in-flight coordinator an ``async_auth_flow`` runs, and
        # the 401-recovery refresh). So the marker no longer has to be read
        # between two of them, and reading it first is strictly better: it is
        # then the closest available reading of "the grant this attempt started
        # with", so a peer's ``/mcp reauth`` landing during secret resolution or
        # during our own refresh is not adopted as the grant we failed on.
        #
        # Adopting it would restore the defect this change fixes: the block would
        # name a grant the attempt never presented, a working grant is never
        # re-obtained, and the marker would therefore never move again — a server
        # dead for the life of the process on a healthy credential. Conversely, a
        # marker taken LATER, after our own rotation, is the mirror-image bug: the
        # block would re-arm itself on every attempt that rotates, spending a
        # refresh token once per tick in every process (agent review round 1,
        # blocker-1, measured at 30 connects over 30 polls).
        if attempt is not None:
            attempt.marker = self._grant_marker(name)
        # Registration is COLLECTED in the resolver and applied here on the loop:
        # the value goes into live redaction sets that this loop iterates while
        # scrubbing output, and adding to a set another thread is iterating is a
        # RuntimeError in the response path rather than a scrubbed line.
        resolved_values: list[str] = []
        resolve_kwargs = {
            "base": Path(self.secret_base) if self.secret_base is not None else None,
            "register": resolved_values.append,
        }
        if has_references(cfg):
            # ONLY here is there blocking disk/broker work to keep off the loop.
            # A config with no reference resolves to itself in one comparison and
            # reads no store, so hoisting it would add a thread hop to every
            # connect and perturb the connect round's cancellation timing for no
            # benefit at all.
            transport_cfg = await asyncio.to_thread(
                resolve_config_secrets, name, cfg, **resolve_kwargs
            )
        else:
            transport_cfg = resolve_config_secrets(name, cfg, **resolve_kwargs)
        # BEFORE the child can start: the value has to be scrubbable by the time
        # anything it prints could reach a sink.
        for value in resolved_values:
            self.register_secret_redaction(value)
        timeout_s = resolve_mcp_timeout_s(transport_cfg)
        await self._ensure_oauth_fresh(name, transport_cfg)
        stack = AsyncExitStack()
        # One collector per connect ATTEMPT, so a retry never quotes the
        # previous attempt's stderr as this one's reason. Made unconditionally:
        # a remote transport spawns nothing, so its collector stays empty and
        # both methods below are then no-ops by construction rather than by a
        # branch someone has to keep in step with the transport list.
        stderr_log = McpServerStderr(name)
        # One watcher per connect ATTEMPT, for the same reason the stderr
        # collector is: a retry must never quote the previous attempt's 401 as
        # this one's reason. Owned here rather than inside the transport helper
        # because the error path below — which is where the opaque failure has
        # to be re-labelled — cannot reach the connection object on failure.
        url = getattr(cfg, "url", None)
        challenge_watcher = _AuthChallengeWatcher(url) if isinstance(url, str) and url else None
        try:
            # ``force_brokered`` is passed ONLY on the retry. The helper is a test
            # seam several cells replace with a fixed signature; paying a new
            # keyword on every ordinary connect would break every one of them for
            # a flag that is False almost always.
            extra = {"force_brokered": True} if _force_brokered else {}
            conn = await self._open_transport_and_session(
                stack,
                name,
                transport_cfg,
                timeout_s,
                stderr_log,
                interactive=interactive,
                challenge_watcher=challenge_watcher,
                **extra,
            )
            # Every ``stack.enter_async_context`` above ran in THIS task, so this
            # task is the host of the transport/session anyio cancel scopes.
            # Record it so ``disconnect_all`` can tell caller-task stacks apart
            # from session stacks opened in short-lived connect child tasks.
            conn.stack_task = asyncio.current_task()
            # The live connection carries the PRISTINE config, never the resolved
            # one: ``ServerConnection`` is a plain dataclass, six registration
            # paths install it, and the only things that read ``conn.config`` are
            # the timeout resolver and the command/args security log — neither of
            # which needs a value. Holding the reference form here keeps resolved
            # secrets off an object whose repr and lifetime are not this seam's to
            # control, and it is what the interactive login path already restores
            # for the same reason (see ``connect_configured_server``).
            conn.config = cfg
            tools = await self._list_all_tools(conn.live_session)
        except BaseException as exc:
            # Tear down FIRST: for a stdio child this stops the process and
            # drains its stderr so the tail is complete by the time ``explain``
            # quotes it; for the streamable-HTTP transport this is where the
            # anyio task group's scope exits, which is ITSELF where a failure
            # raised inside the auth flow surfaces — anyio delivers that
            # failure to the awaiting task as a CancelledError first, and the
            # group's ``__aexit__`` then re-raises it as an ExceptionGroup.
            close_exc: BaseException | None = None
            try:
                await stack.aclose()
            except BaseException as ce:  # noqa: BLE001 — examined below, never lost
                close_exc = ce
            # ONE BROKER RETRY AFTER A LOCAL 401 (real-node QA, cloud-node-1).
            # A row that LOOKS like a local grant but cannot serve a bearer — an
            # emptied row, or a tombstoned refresh token ``server_has_stored_grant``
            # now refuses — made the local path win over the borrow and produced a
            # bare 401 with no borrow ever attempted. If this device is a holder
            # that may borrow, try exactly ONCE with ``BrokeredBearerAuth``. The
            # recursive call passes ``_force_brokered=True`` and ``attempt=None``:
            # depth is therefore bounded at one, and the attempt marker taken by
            # the first try (the grant it actually presented) is not overwritten
            # by the retry.
            if (
                close_exc is None
                and not _force_brokered
                and self._broker_retry_available(transport_cfg, exc)
            ):
                return await self._connect_server(
                    name,
                    cfg,
                    interactive=interactive,
                    attempt=None,
                    _force_brokered=True,
                )
            # ONE pop for the whole classification, whatever the exception turns
            # out to be, so a record cannot leak into a later connect of the
            # same server. It is consumed below only by the cancellation arm,
            # and only when this cancellation did NOT come from outside — a
            # record armed by a refused unlocked refresh must never turn a
            # genuine dispose/epoch teardown into a reconnect.
            #
            # NOTE the pop happens only in the cancellation arm, not on every
            # failure path: a record can only be CONSUMED here, and popping
            # earlier threw one away on ordinary failures — with a single slot
            # per server that silently killed a concurrent connect's retry. The
            # ledger holds one record per refusal (several per server), so a
            # second concurrent connect's refusal is still there for it, and a
            # record this arm does not believe is still discarded (see below),
            # never left to be misattributed to a later cancellation.
            # A GENUINE external cancellation (dispose/reload/esc) keeps its
            # priority even when the teardown surfaced a grouped auth error:
            # the task itself was asked to cancel (``cancelling() > 0``), and
            # converting that into an auth failure would toast + suspend a
            # server for what was actually the user leaving. anyio's own
            # internal delivery — the auth flow failing inside the transport's
            # task group — raises CancelledError WITHOUT marking this task as
            # cancelling, which is exactly what lets the two be told apart.
            # Consume ONE record for this server the moment the cancellation is
            # recognised, and decide what it is WORTH below. Gating the pop on
            # the exception type is deliberate: only this arm can use a record,
            # and popping it on every failure path threw it away for nothing —
            # with a single slot per server that silently killed a concurrent
            # connect's retry. Consuming it here also means it is discarded even
            # when the guard below (a genuine dispose) outranks it, so it cannot
            # be misattributed to a later, unrelated cancellation of the same
            # server. The ledger holds one record per refusal, so a second
            # concurrent connect's refusal is still there for its own arm.
            reason_code = (
                REFRESH_CONTENTION.pop(url)
                if isinstance(exc, asyncio.CancelledError) and isinstance(url, str) and url
                else None
            )
            current = asyncio.current_task()
            externally_cancelled = (
                current is not None
                and current.cancelling() > 0
                and (
                    isinstance(exc, asyncio.CancelledError)
                    # The cancel can also land DURING ``stack.aclose()`` — then
                    # it rides ``close_exc`` while ``exc`` carries the original
                    # failure, and converting would swallow the pending
                    # cancellation (F12).
                    or isinstance(close_exc, asyncio.CancelledError)
                )
            )
            if externally_cancelled:
                if isinstance(exc, asyncio.CancelledError):
                    raise
                assert isinstance(close_exc, asyncio.CancelledError)
                raise close_exc
            # An abandoned grant (browser closed, consent left unanswered,
            # idle guard fired) arrives as a bare CancelledError with NO
            # cancelling count: the flow raises it raw precisely because the
            # SDK's transport swallows ordinary auth exceptions (see
            # ``LoopbackAuthFlow.callback_handler``). The ABANDONED_GRANTS
            # ledger is the channel the message actually travelled on; the
            # externally_cancelled guard above has already kept a REAL task
            # cancellation's priority, so a recorded abandonment here can be
            # re-voiced as the receipt the user reads.
            if isinstance(exc, asyncio.CancelledError):
                # A refusal re-voice comes FIRST among the things a bare
                # cancellation can mean: the coordinator declined to spend the
                # refresh token and recorded WHY on its way out, and the
                # transport rewrote that reason into this bare
                # ``CancelledError``. Re-voicing it is what lands it in
                # ``_reconnect``'s generic arm (backoff retry, no auth block)
                # instead of looking like a dispose — or, for a token that may
                # already be spent, what makes the user-visible reason the
                # actionable reauth command instead of "authorization expired".
                # The externally_cancelled guard above has already run, so a
                # genuine teardown never reaches here.
                if reason_code is not None:
                    assert isinstance(url, str)
                    if reason_code == REFRESH_REFUSAL_UNCONFIRMED:
                        raise McpRefreshUnconfirmedError(url) from exc
                    raise McpRefreshContendedError(url, reason_code=reason_code) from exc
                from local_operator.mcp.auth import (
                    ABANDONED_GRANTS,
                    McpLoginCancelledError,
                )

                flow = self._oauth_flows.pop(url, None) if isinstance(url, str) else None
                if flow is not None and ABANDONED_GRANTS.pop(flow):
                    raise McpLoginCancelledError(
                        "the browser never completed the authorization — the login "
                        "was probably cancelled (tab closed, or the consent left "
                        "unfinished). Run /mcp login again to retry."
                    ) from exc
            # An OAuth grant requirement is not a transport failure: surface it
            # as the clean type so callers (startup toast, reconnect breaker,
            # /mcp login) can recognise it. It can ride EITHER the original
            # exception or the group the task raised on close, so check both —
            # otherwise the actionable error reads as an opaque TaskGroup
            # failure or, worse, a bare CancelledError.
            for candidate in (exc, close_exc):
                if candidate is None:
                    continue
                auth_exc = _unwrap_auth_required(candidate)
                if isinstance(auth_exc, McpAuthRequiredError):
                    raise auth_exc from candidate
            if isinstance(exc, asyncio.CancelledError):
                # A bare CancelledError that reaches THIS line is anyio's own
                # internal delivery — a task-group sibling died — and that is
                # the shape a dead NETWORK arrives in: the streamable-HTTP
                # transport's own reader or writer dying is what a refused
                # connection, a DNS failure and a TLS error ALL look like from
                # this vantage point.
                #
                # A bare cancellation is NOT by itself proof of a transport
                # death, and this arm converts it anyway, because the
                # alternative is the silent server it exists to fix. What is
                # ruled out first is cancellation from OUTSIDE: any task
                # cancellation returns from ``externally_cancelled`` above
                # (that is where ``reload()``, ``disconnect_server()`` and an
                # esc/dispose all land — they cancel a connect without setting
                # ``self._disposed``, which is why this is not narrowed to
                # ``disconnect_all``, the one canceller that DOES set it and is
                # additionally checked here).
                #
                # Two in-tree cases then reach this line as a bare, unarmed
                # cancellation with the wire intact, and they are accepted
                # rather than excepted (agent review R1-4):
                #
                # * a refresh refusal whose REFRESH_CONTENTION record a
                #   concurrent connect for the same URL already consumed, so
                #   ``REFRESH_CONTENTION.pop(url)`` above yields None and no
                #   reason code is re-voiced — the single-use ledger
                #   ``test_the_contention_record_is_single_use`` codifies;
                # * an abandoned interactive login whose ``_oauth_flows[url]``
                #   entry another connect for the same URL superseded, so
                #   ``ABANDONED_GRANTS.pop`` misses and the "login was
                #   cancelled" receipt is never raised.
                #
                # Both need two connects to one server at the same time, and
                # both then settle as ``network: cannot reach <host>`` where
                # the base stayed silent — a wrong LAYER word, not a lost
                # failure. Narrowing the arm to fire only with sibling
                # evidence would buy the correct word back and pay for it with
                # the silent wedge this change exists to remove, so the
                # precondition is recorded here rather than tightened.
                #
                # Re-raised unchanged it read as a teardown to _finish_pending,
                # which drops CancelledError on purpose, so the server stayed in
                # ``_startup_deferred`` for the life of the process:
                # ``startup_settling()`` never went False, the outcome never
                # became reportable, and because a settling outcome is
                # deliberately silent, the ONE fault class that takes out
                # several servers at once reported NOTHING. Measured on the
                # reproduction in tests/unit/mcp/test_mcp_transport_failure.py:
                # two unreachable servers, zero failures recorded, and
                # ``startup_settling()`` still True after 15 s of polling.
                if self._disposed:
                    raise
                # The detail comes from the SIBLING failure when there is one:
                # ``stack.aclose()`` above is where the transport's task group
                # re-raises what actually died, as an ExceptionGroup around the
                # httpx/anyio error (measured: ``ExceptionGroup('unhandled
                # errors in a TaskGroup', [ConnectError('[Errno 8] nodename nor
                # servname provided, or not known')])`` for a DNS failure). The
                # bare cancellation itself names no layer, so without this every
                # transport death would read "cannot reach <host>" — true, but
                # blind to the difference between a refused port, a dead
                # resolver and a TLS handshake, which is exactly the difference
                # a user needs to act. Falls back to "unreachable" when the
                # group holds only the cancellation (an abandoned grant, a
                # cancelled request): nothing there identifies a layer.
                # The synthetic transport error below loses the sibling type.
                # Preserve only bounded facts, never the exception or its text.
                if close_exc is not None and url and (observation := CONNECT_OBSERVATION.get()):
                    _observe_http_errors(_exception_leaves(close_exc), observation, url)
                sibling = _transport_failure(close_exc, url) if close_exc is not None else None
                detail = sibling[0] if sibling is not None else "unreachable"
                # Converted and then FALLEN THROUGH to the shared tail below,
                # rather than raised here: the tail is where
                # ``stderr_log.report_failure`` runs and where ``explain``
                # quotes a stdio child's stderr, so an early return would lose
                # "command not found: gh" — the reason a local server that
                # never reaches the wire died. ``url`` is the configured
                # endpoint this attempt used; a stdio server's is None, which
                # keeps the failure reported but NOT counted as the user's
                # connectivity being down (see ``_is_network_failure``).
                exc = McpTransportError(url if isinstance(url, str) and url else None, detail)
            if not isinstance(exc, Exception):
                raise  # KeyboardInterrupt & co. propagate unchanged
            # An authorization refusal the SDK flattened into opaque transport
            # text ("Server returned an error response" / "unauthorized
            # access"). Only converted when the hook ACTUALLY saw a 401/403 on
            # the MCP endpoint, so a genuinely down server, a DNS failure or a
            # TLS error keeps reporting as the network problem it is \u2014
            # mislabelling an outage as "run /mcp login" would be worse than
            # the opaque message this replaces.
            challenge = await self._challenge_error(
                cfg,
                challenge_watcher,
                # A transport failure is the one shape where a LATENT challenge
                # outranks the last-request verdict: the peer answered a 401 on
                # this attempt, so the server is up and refusing us even when
                # the SDK's retry died before a second response arrived (Q1-1).
                # Every other failure keeps the conservative reading.
                prefer_observed=isinstance(exc, McpTransportError),
            )
            if challenge is not None:
                raise challenge from exc
            stderr_log.report_failure(f"failed to connect: {exc}")
            # The CAUSE is kept, deliberately, and `from exc` is not a formality:
            # the round reads the chained exception to tell a cancellation apart
            # from a network failure, so suppressing it (`from None`) changed how
            # a bare-cancellation attempt SETTLED and left the startup round
            # waiting until its ceiling
            # (`test_a_bare_cancellation_settles_the_round_as_a_network_failure`).
            # Keeping the chain while losing the secret means sanitizing the
            # cause's own text instead of dropping it — see
            # `redaction.sanitize_exception`, which `explain` calls.
            raise stderr_log.explain(exc) from exc

        # THE SUCCESS WITNESS IS WRITTEN HERE — after the connect stood up end to
        # end (transport entered, session initialized, tools listed) and before
        # the tools are attached to the connection.
        #
        # Why POSITIVE evidence is needed at all, when every other persisted fact
        # about a grant is a verdict about its failure or a statement that it was
        # replaced: a sibling's refresh CARRIES the chain stamp forward, so a
        # session blocked by a temporary provider rejection watches a stamp that
        # never moves while the credential demonstrably works in another process
        # (measured: ``auth-required`` for 60 polls, while ``main`` healed it only
        # by retrying on every tick — the storm this feature exists to remove).
        # See :data:`~local_operator.mcp.auth.GRANT_OK_KEY`.
        #
        # Why THIS position: a witness is a claim that the grant works, so it may
        # only be written by a path that has proved it — the placement mutation
        # that writes before the transport reds both
        # ``test_a_failed_connect_writes_no_success_witness`` and an existing
        # rotation test, precisely because a failed connect is evidence about
        # nothing. Best-effort throughout: this runs on a path that has already
        # succeeded, and a store failure must never turn a live server into a
        # failed connect.
        self._record_grant_ok(name)
        conn.tools = tools
        # This connect got IN: the server accepted us, so any "it refused us and
        # has no OAuth" observation this process recorded is disproved. Without
        # this, a transient 403 (a WAF or rate-limit edge that later cleared) kept
        # the catalog row claiming ``signed_in: false`` + ``add_key`` for the life
        # of the daemon, and that claim is what the desktop writes a SECOND key
        # header on the strength of (review round 3, R3-m2). Cleared HERE rather
        # than in the desktop host so every surface that connects — a Test, a
        # login, the TUI, the CLI, a session's startup round — clears it.
        if isinstance(url, str) and url:
            from local_operator.mcp.auth import forget_refused_challenge

            forget_refused_challenge(url)
        if self.tool_cache is not None:
            self.tool_cache.put(
                name,
                [_tool_to_cache_entry(tool) for tool in tools],
                config_digest(self._configs.get(name)),
            )
        return conn

    def _record_grant_ok(self, name: str) -> None:
        """Write the success witness for ``name``, best-effort, never raising.

        Deliberately shaped like :meth:`_grant_marker`, its read-side sibling: the
        same ``url``-truthiness test for "can this server carry a grant at all"
        (a stdio server has no OAuth row), the same local import (so a
        config-only caller never pays for the auth module), and the same
        swallow-everything contract, because BOTH of them are best-effort facts
        about a server that is already working or already broken. The storage's
        own :func:`~local_operator.mcp.auth.payload_carries_grant` check is the
        real gate: an HTTP server with no grant in its row writes nothing.

        The write is synchronous and small (one row read, one conditional row
        write — measured for this write itself at 196-230 us median, p90
        1.2-1.3 ms, on a loaded host; QA round 2, Q6). It runs on the
        event loop at the END of a connect that has already done PRM/ASM
        discovery, a token exchange and a ``tools/list``, so its share of the
        connect is not measurable against those.
        """
        cfg = self._configs.get(name)
        url = getattr(cfg, "url", None)
        if not url:
            return
        try:
            from local_operator.mcp.auth import McpTokenStorage

            McpTokenStorage(str(url), self._effective_auth_store()).record_grant_ok()
        except Exception:  # noqa: BLE001 — the witness is best-effort
            logger.debug("MCP success-witness write failed for %r", name, exc_info=True)

    def register_secret_redaction(self, value: str) -> None:
        from local_operator.mcp.redaction import register

        register(value)
        if self._register_secret is not None:
            self._register_secret(value)

    async def _open_transport_and_session(
        self,
        stack: AsyncExitStack,
        name: str,
        cfg: MCPServerConfig,
        timeout_s: float | None,
        stderr_log: McpServerStderr,
        *,
        interactive: bool = False,
        challenge_watcher: "_AuthChallengeWatcher | None" = None,
        force_brokered: bool = False,
    ) -> ServerConnection:
        """Enter the transport + ClientSession context managers on ``stack``.

        ``cfg`` is the TRANSPORT config: the resolved one from
        ``_connect_server``, whose references have already been substituted, so
        this helper never sees a ``${NAME}`` and never touches the store.

        ``stderr_log`` is what the stdio transport writes the child's stderr to
        instead of the terminal. The remote transports spawn nothing and leave
        it untouched.

        ``interactive`` is forwarded to the OAuth provider builder: only an
        explicit login may open a browser.
        """
        import mcp.types as mcp_types
        from mcp.client.session import ClientSession

        conn = ServerConnection(
            name=name,
            config=cfg,
            stack=stack,
            source=self._sources.get(name, ""),
        )

        if isinstance(cfg, MCPStdioServerConfig):
            streams_cm = _stdio_transport(
                cfg,
                lambda: conn.closed_event.set(),
                stderr_log,
                start_new_session=getattr(self, "_detach_stdio", None),
            )
        elif isinstance(cfg, MCPHttpServerConfig):
            from mcp.client.streamable_http import (
                create_mcp_http_client,
                streamable_http_client,
            )

            oauth_provider = self._build_oauth_auth(
                cfg.url, cfg, interactive=interactive, force_brokered=force_brokered
            )
            http_client = create_mcp_http_client(
                headers=dict(cfg.headers) or None,
                auth=oauth_provider,
            )
            # Watch the RESPONSE status directly. By the time a 401 reaches us
            # through ``session.initialize()`` the SDK has replaced it with a
            # generic ``MCPError(-32603, 'Server returned an error response')``
            # carrying no status code at all, so this hook is the only place
            # the authorization failure is still identifiable. It records the
            # observation and raises nothing; the connect's error path reads
            # what it saw (see ``_challenge_error``). BOTH hooks are required:
            # the request hook is what ties the verdict to the request whose
            # outcome is being classified, so a retry that dies before any
            # response cannot leave an earlier 401 latched (F5).
            if challenge_watcher is not None:
                conn.auth_challenge = challenge_watcher
                http_client.event_hooks["request"].append(challenge_watcher.begin)
                http_client.event_hooks["response"].append(challenge_watcher.observe)
            streams_cm = streamable_http_client(cfg.url, http_client=http_client)
        elif isinstance(cfg, MCPSseServerConfig):
            from mcp.client.sse import sse_client
            from mcp.client.streamable_http import create_mcp_http_client

            oauth_provider = self._build_oauth_auth(
                cfg.url, cfg, interactive=interactive, force_brokered=force_brokered
            )

            def _sse_http_client_factory(
                headers: dict[str, str] | None = None,
                timeout: Any = None,
                auth: Any = None,
            ) -> Any:
                http_client = create_mcp_http_client(
                    headers=headers,
                    timeout=timeout,
                    auth=auth,
                )
                # Mirror Streamable HTTP: observe response status directly on the
                # configured SSE endpoint so a 401/403 challenge on the SSE
                # handshake is classified as ``McpAuthChallengeError`` instead of
                # an opaque transport failure.
                if challenge_watcher is not None:
                    conn.auth_challenge = challenge_watcher
                    http_client.event_hooks["request"].append(challenge_watcher.begin)
                    http_client.event_hooks["response"].append(challenge_watcher.observe)
                return http_client

            streams_cm = sse_client(
                cfg.url,
                headers=dict(cfg.headers) or None,
                httpx_client_factory=_sse_http_client_factory,
                auth=oauth_provider,
            )
        else:  # pragma: no cover - validation rejects unknown shapes
            raise McpConnectionError(f"unsupported MCP transport for {name!r}")

        read_stream, write_stream = await stack.enter_async_context(streams_cm)

        async def _message_handler(message: IncomingMessage) -> None:
            await self._on_session_message(name, conn, message)

        session = ClientSession(
            read_stream=read_stream,
            write_stream=write_stream,
            read_timeout_seconds=timeout_s,
            message_handler=_message_handler,
            client_info=mcp_types.Implementation(name="local-operator", version="2.0"),
        )
        await stack.enter_async_context(session)
        await session.initialize()
        conn.session = session
        return conn

    def _effective_auth_store(self) -> ManagedAuthStore | None:
        """The injected session store, or one this manager owns and closes."""
        if self.auth_store is not None:
            return self.auth_store
        try:
            from local_operator.providers.auth_store import AuthStore

            self.auth_store = AuthStore()
            self._owns_auth_store = True
            return self.auth_store
        except Exception:  # pragma: no cover - environment dependent
            logger.debug("providers.auth_store unavailable", exc_info=True)
            return None

    async def server_supports_oauth_login(self, cfg: MCPServerConfig) -> bool:
        """Whether an explicit ``/mcp login`` on ``cfg`` may proceed.

        The manager-owned eligibility operation, and the only one a front end
        should call. It exists because the answer depends on THIS manager's
        effective auth store: a session running against an injected store holds
        its grants there, and a gate that consulted the default machine store
        instead refused a login for a server this same manager had just
        classified as needing ``reauth`` whenever discovery was unavailable
        (F6). Keeping the store inside the manager also means no caller has to
        know the store exists.

        Delegates the policy itself to
        :func:`~local_operator.mcp.auth.probe_oauth_capability`, so the static
        refusals and the one-shot discovery probe stay in a single place.
        """
        from local_operator.mcp.auth import probe_oauth_capability

        return await probe_oauth_capability(cfg, self._effective_auth_store())

    def _build_oauth_auth(
        self,
        url: str,
        cfg: MCPServerConfig,
        *,
        interactive: bool = False,
        force_brokered: bool = False,
    ) -> OAuthClientProvider | BrokeredBearerAuth | CustodyBearerAuth | None:
        """The auth this server's HTTP client is built with.

        TWO SHAPES, decided by where the grant lives:

        * the ``OAuthClientProvider`` built below — the local case, byte-identical to
          the path before credential brokering existed; and
        * ``network.credentials.mcp_bearer.BrokeredBearerAuth`` — a server whose grant
          lives on ANOTHER device this one is a holder for, when this device has no
          local row at all.

        THE BROKERED BRANCH IS NOT IN THE REFRESH, and the design's hook point was
        wrong here (build plan §0 finding 6): ``ensure_mcp_oauth_fresh`` returns
        ENDPOINTS, not tokens, and tokens reach the wire through the SDK
        ``OAuthClientProvider`` built here. So a brokered MCP credential is a
        DIFFERENT ``httpx2.Auth`` injected at this seam — it never builds a provider,
        never touches ``McpTokenStorage``, and never binds the loopback callback port
        the local flow needs.

        ``interactive`` decides whether the LOCAL flow may open a browser (only an
        explicit login). The eligibility test is the SAME for a background connect
        and an explicit login. An interactive login that needs the question answered
        by the network has already had it answered by
        :func:`~local_operator.mcp.auth.probe_oauth_capability` before reaching
        here, and that probe records its result in the challenge ledger this
        test reads — so widening the gate on ``interactive`` would only let a
        known-public or API-key server through (F3) without enabling anything
        a real OAuth server needs.
        """
        # NOT ``cfg.auth.type == 'oauth'`` any more. A config imported from a
        # foreign tool (Codex, issue #367) carries only a ``url`` — that tool
        # keeps its grants elsewhere, so its format has no auth block to copy.
        # Gating on the static block alone meant those servers connected with
        # no credentials and got a 401 they could not act on. The capability
        # test is transport-level (explicit block, OR a stored grant, OR an
        # observed OAuth challenge) so it names no config source and every
        # format benefits equally.
        from local_operator.mcp.auth import server_is_oauth_capable

        # THE BROKERED BRANCH, taken ONLY when this device has no local grant for the
        # server AND a placement entry names another device as its owner. Both halves
        # matter: a local row always wins (the local path below is byte-identical,
        # which is the non-regression guarantee), and a device with no placement at
        # all never reaches here because its store carries no mesh client.
        brokered = self._brokered_mcp_auth(url, ignore_local=force_brokered)
        if brokered is not None:
            return brokered

        # Refresh custody (design §4.6.2, S3): while an active refresh_custody
        # lease exists for this server's key, the lease service is the single
        # refresher. Use CustodyBearerAuth (POST …/bearer) instead of the local
        # OAuthClientProvider so no local refresh can spend the refresh token.
        # Imported here so httpx2 only arrives when custody is actually active.
        try:
            from local_operator.remote_compute.credential_lease_custody import (
                custody_active_for_key,
            )

            # Root the gate at the manager's auth-store config dir when it has
            # one (tests/injected stores), not just the process default.
            custody_root = getattr(self._effective_auth_store(), "_config_dir", None)
            if custody_active_for_key(f"mcp:{url}", custody_root):
                from local_operator.remote_compute.custody_bearer import (
                    CustodyBearerAuth,
                )

                return CustodyBearerAuth(key=f"mcp:{url}", url=url, config_dir=custody_root)
        except Exception:  # noqa: BLE001 — a custody read failure keeps the local path
            logger.debug("credential custody check failed for %r", url, exc_info=True)

        if not server_is_oauth_capable(cfg, self._effective_auth_store()):
            return None
        try:
            from local_operator.mcp.auth import build_oauth_provider

            provider = build_oauth_provider(
                url,
                cfg,
                store=self._effective_auth_store(),
                interactive=interactive,
                endpoints=self._oauth_endpoints.get(url),
                leaving=self._is_leaving,
            )
        except Exception:
            logger.warning(
                "OAuth wiring unavailable for %r; connecting unauthenticated",
                url,
                exc_info=True,
            )
            return None
        # Record the grant's flow by server URL: an abandoned grant crosses
        # the transport as a raw CancelledError (the SDK swallows ordinary
        # auth exceptions), and ``_connect_server``'s error path cannot reach
        # the provider from there — this map is how it finds the flow to
        # consult the ABANDONED_GRANTS ledger.
        flow = getattr(provider, "_loopback_flow", None)
        if flow is not None:
            self._oauth_flows[url] = flow
        return provider

    def _broker_retry_available(self, cfg: MCPServerConfig, exc: BaseException) -> bool:
        """Whether a failed LOCAL connect may be retried once through the broker.

        Both halves are required, and neither is a policy of its own:

        * the failure is an auth shape (a 401/challenge or a dead grant the auth
          layer refused) — a transport or schema error must not be retried;
        * this device may borrow the key AND a local grant was what the attempt
          used. ``server_has_stored_grant`` is now the USABLE test, so a row that
          cannot serve is exactly the case that still qualifies here (the local
          path was taken because ``_brokered_mcp_auth`` reads the same predicate
          — once it reads False, ``_build_oauth_auth`` already chose the broker
          and the retry condition is unreachable).
        """
        url = getattr(cfg, "url", None)
        if not isinstance(url, str) or not url:
            return False
        if not isinstance(
            _unwrap_auth_required(exc), (McpAuthRequiredError, McpAuthChallengeError)
        ):
            return False
        store = self._effective_auth_store()
        client = getattr(store, "mesh_client", None)
        if client is None:
            return False
        from local_operator.mcp.auth import server_has_stored_grant
        from local_operator.network.credentials.types import credential_key_for_mcp

        if not client.should_borrow(credential_key_for_mcp(url)):
            return False
        try:
            return server_has_stored_grant(url, store)
        except Exception:  # noqa: BLE001 — an unreadable store cannot justify a retry
            return False

    def _brokered_mcp_auth(self, url: str, *, ignore_local: bool = False) -> Any:
        """A borrowed bearer for an MCP server whose grant lives elsewhere, or ``None``.

        ``server_has_stored_grant`` is the local-wins test, and it is asked FIRST: a
        device that HAS a grant for this server must keep using it — both because that
        is the account the operator signed in with here, and because the local path is
        the one whose behaviour this slice promises not to change.
        """
        store = self._effective_auth_store()
        client = getattr(store, "mesh_client", None)
        if client is None:
            return None
        # Function-local, like every other cross-package import on this path: the MCP
        # package must stay importable where the network package's heavier siblings
        # are not, and this branch is only ever reached on a device that brokers.
        from local_operator.network.credentials.types import credential_key_for_mcp

        key = credential_key_for_mcp(url)
        if not client.should_borrow(key):
            return None
        if ignore_local:
            # THE RETRY PATH ONLY. The first attempt used the local path and the
            # server refused it; asking the same predicate again would answer
            # "local" and return ``None`` — the retry has to be allowed to
            # override the local-wins rule exactly once.
            pass
        else:
            try:
                from local_operator.mcp.auth import server_has_stored_grant

                if server_has_stored_grant(url, store):
                    return None
            except Exception:  # noqa: BLE001 — an unreadable store must not invent a borrow
                return None
        # Imported HERE, not at module scope: this module keeps a lazy-SDK property
        # (see _TRANSPORT_EXC_DETAIL), and the brokered auth subclasses ``httpx2.Auth``.
        # Reaching this line requires a mesh client, so the dependency arrives only on
        # a device that actually borrows.
        from local_operator.network.credentials.mcp_bearer import BrokeredBearerAuth

        return BrokeredBearerAuth(url=url, key=key, client=client)

    async def _challenge_error(
        self,
        cfg: MCPServerConfig,
        watcher: "_AuthChallengeWatcher | None",
        *,
        prefer_observed: bool = False,
    ) -> McpAuthChallengeError | None:
        """Turn an OBSERVED 401/403 into an actionable error, or ``None``.

        ``None`` for every failure the watcher did not see a challenge on, so
        an unreachable host, a DNS failure or a TLS error keeps its own
        message. That conservatism is the point: routing a network outage into
        "run /mcp login" would be a worse error than the opaque one.

        ``prefer_observed`` widens the evidence to *any* challenge this connect
        attempt saw and has not since disproved
        (:attr:`_AuthChallengeWatcher.saw_challenge`), and the transport-failure
        arm is the only caller that passes it. WHERE that matters: the peer
        answered a 401 and the transport then gave up on a retry that produced no
        second response, so the last-request verdict is ``None`` while the server
        is demonstrably up and refusing us. Reading the challenge there is the
        honest classification and it is the one the PR's contract promises; the
        default stays last-request-only because for a failure the peer never
        answered, the transport label is right (F5).

        The latch is bounded by the peer's answers, which matters here rather
        than in the watcher: an endpoint response that is NOT a challenge clears
        it, so a 401 the attempt went on to satisfy cannot re-verdict the connect
        — and cannot write the durable challenge record below either (review
        round 2, R2-1).

        On a real challenge this runs metadata discovery once to learn whether
        an OAuth authorization server actually exists. Discovery is only paid
        on a connect that has ALREADY failed, so the happy path and the
        no-auth-needed server (which never challenges) add no latency. The
        answer is recorded in the challenge ledger, which is what lets the NEXT
        connect and ``/mcp login`` treat this server as auth-capable.
        """
        if watcher is None:
            return None
        status = watcher.status_code
        if status is None and prefer_observed:
            status = watcher.saw_challenge
        if status is None:
            return None
        url = watcher.server_url
        from local_operator.mcp.auth import (
            discover_oauth_endpoints,
            record_oauth_challenge,
            server_has_stored_grant,
        )

        oauth_available = False
        try:
            # Deliberately NOT forced past the process cache, unlike the explicit
            # ``/mcp login`` gate: this sits on the per-CONNECT path, so it is
            # the caller the answered-negative cache exists for. A server that
            # publishes no metadata reports the same ``oauth_available=False``
            # either way — the value handed to ``record_oauth_challenge`` is
            # unchanged, only the number of probes behind it is.
            oauth_available = await discover_oauth_endpoints(url) is not None
        except Exception:  # noqa: BLE001 — discovery is best-effort; wording degrades, not the flow
            logger.debug("challenge discovery failed for %s", url, exc_info=True)
        record_oauth_challenge(url, oauth_available=oauth_available)
        return McpAuthChallengeError(
            url,
            status_code=status,
            oauth_available=oauth_available,
            has_stored_grant=server_has_stored_grant(url, self._effective_auth_store()),
        )

    async def _ensure_oauth_fresh(self, name: str, cfg: MCPServerConfig) -> None:
        """Proactively refresh an OAuth grant before connecting (best-effort).

        Spends a stored refresh token against the DISCOVERED token endpoint so
        a day-old access token never forces a browser grant on startup, and
        caches the discovered endpoints for the provider. Never raises: a
        failed refresh simply leaves the stored token as-is, and the provider's
        non-interactive redirect handler is what turns the resulting grant
        attempt into an actionable error instead of a login tab.
        """
        url = getattr(cfg, "url", None)
        if not url:
            return
        # Same widened test as ``_build_oauth_auth``, and for the same reason:
        # a server whose OAuth-ness we learned from a stored grant or a live
        # challenge deserves the proactive refresh too, or its first connect
        # after a restart spends a browser grant it did not need.
        from local_operator.mcp.auth import server_is_oauth_capable

        if not server_is_oauth_capable(cfg, self._effective_auth_store()):
            return
        if self._is_leaving():
            # The teardown gate, on the site the PROVIDER GATE cannot reach: a
            # connect still in flight while ``disconnect_all`` runs reaches the
            # proactive refresh before any provider exists, and this exchange
            # would be one more POST from a process that is leaving. Skipped
            # rather than refused — the connect is being cancelled anyway, and
            # the store is left exactly as it was.
            logger.info(
                "MCP proactive refresh skipped for %r: this manager is tearing down, so "
                "no token POST is made [writer: refresh leaving gate]",
                name,
            )
            return
        try:
            from local_operator.mcp.auth import ensure_mcp_oauth_fresh

            endpoints = await ensure_mcp_oauth_fresh(url, cfg, store=self._effective_auth_store())
        except Exception:  # noqa: BLE001 — refresh is best-effort; degrade, don't fail
            logger.debug("MCP proactive refresh failed for %r", name, exc_info=True)
            return
        if endpoints is not None:
            self._oauth_endpoints[url] = endpoints

    @staticmethod
    def _auth_required_text(
        name: str,
        exc: "McpAuthRequiredError | McpAuthChallengeError",
        *,
        brokered_owner: str | None = None,
        credential_hint: str = "",
    ) -> str:
        """The startup-toast wording for a server that needs an OAuth login.

        Leads with the COMMAND that fixes it rather than the diagnosis. The
        toast renders this after a ``failed: <name> — `` prefix and then clamps
        to the card width, so the tail is what gets truncated: putting the
        command first keeps the one actionable thing on screen even on a narrow
        terminal, where ``needs authorization — /mcp login <name>`` used to
        sever the command mid-word (design review D1). One ``—`` only, so the
        composed line is not a chain of dashes (D4). The same string lands in
        the durable transcript notice and in ``/mcp``, so one helper keeps all
        three surfaces agreeing.

        The command is BARE (``/mcp reauth <name>``, not ``run /mcp reauth
        <name>``), and that is a measurement rather than a style choice (design
        review D9): the ``run `` wrapper spends four cells, which is exactly the
        shortfall that pushed the reason past the toast card's clamp at 100
        columns and cut the server name mid-word at 44. The bare form is also
        the app's own habit for a runnable command (``/       command picker``
        on the splash, ``sign-in expired — /login kimi`` in the usage panel),
        and the name argument has to stay: ``/mcp reauth`` with no name is
        ``usage: /mcp reauth <name>``, an instruction that errors when followed.

        ``login`` vs ``reauth`` is decided by whether a stored grant exists,
        not guessed. Reaching this error at all means the stored grant could
        not be refreshed non-interactively, so a server we DO hold one for is
        holding a stale one: telling that user to ``login`` points them at a
        command that leaves the dead credential in place, while ``reauth``
        replaces it. A server with nothing stored has never been authorized.

        A challenge carries that fact on itself, already resolved against the
        manager's OWN (possibly injected) store at the instant the failure was
        classified — so it is used as-is. Re-reading the default machine store
        here would answer a different question than the one that produced the
        error, and a session running against an injected store rendered
        ``login`` for a server it demonstrably held a grant for (F4). Only the
        legacy :class:`McpAuthRequiredError`, which carries no such field,
        falls back to a lookup.
        """
        has_stored_grant = getattr(exc, "has_stored_grant", None)
        if credential_hint:
            # THE DURABLE STATUS KNOWS MORE THAN THE EXCEPTION DOES, and the
            # sentence is composed where the status lives (credential_status.py)
            # so every surface says one thing. The hint already names the owner
            # and/or the command that fixes it; see ``_credential_hint``.
            return credential_hint
        if brokered_owner:
            # A BORROWING DEVICE IS A DIFFERENT CASE, and answering it with the local
            # verbs is wrong twice over (review round 1, R1). ``/mcp login <name>`` here
            # cannot work at all on a headless borrower, and on a borrower that CAN open
            # a browser it creates a LOCAL grant that then wins over the borrow
            # (``_brokered_mcp_auth``'s local-wins rule) — a silent account switch. The
            # sign-in this failure is about lives on ``brokered_owner``, so the line names
            # that device and puts the command there; the sentence itself is spelled in
            # ``credentials/messages.py``, which is the one home for operator-facing copy.
            from local_operator.network.credentials.messages import (
                render_borrowed_signin,
            )

            return render_borrowed_signin(brokered_owner, name)
        if has_stored_grant is None:
            from local_operator.mcp.auth import server_has_stored_grant

            has_stored_grant = server_has_stored_grant(exc.server_url)
        # ``detail`` is the ONE place a reason more specific than the default
        # can reach this line, and it is rendered as the tail so the command
        # still leads. Only a refresh that was SENT but never confirmed carries
        # one today (see McpRefreshUnconfirmedError): calling that an expired
        # authorization would send the user looking for a grant that is
        # perfectly valid on disk. It is kept SHORT (``refresh unconfirmed``)
        # because this whole line is the tail of the toast's
        # ``failed: <name> — <line>`` and is therefore clamped twice: at ~58
        # cells the previous sentence-length detail was itself truncated off the
        # card (design review D4), which left the added reason invisible on the
        # first surface the user reads. The command still leads and there is
        # still exactly one dash, which is the rule D4's fix had to preserve.
        # The default tail is the app's EXISTING house phrase for a dead
        # credential (``sign-in expired`` — usage_panel.py), not a new coinage:
        # the user has signed in, and what they need to know is that it stopped
        # working. "authorization expired" spent five more cells to say the same
        # thing less plainly.
        detail = getattr(exc, "detail", None)
        if has_stored_grant:
            return f"/mcp reauth {name} — {detail or 'sign-in expired'}"
        return f"/mcp login {name} to authorize"

    @staticmethod
    def _auth_challenge_text(
        name: str,
        exc: McpAuthChallengeError,
        *,
        brokered_owner: str | None = None,
        credential_hint: str = "",
    ) -> str:
        """The wording for a server that REFUSED us with 401/403.

        Same constraints as :meth:`_auth_required_text`, which this deliberately
        mirrors: it renders after a ``failed: <name> — `` prefix and is clamped
        to the toast card width, so the actionable command leads and the
        diagnosis trails where truncation can eat it (D1). One ``—`` at most, so
        the composed line is not a chain of dashes (D4).

        Two honest cases, and the distinction is the whole point — the previous
        text ("Server returned an error response") named no action at all:

        - the server advertises OAuth, so the user is sent at the command that
          grants it. Which verb is decided exactly as
          :meth:`_auth_required_text` decides it, by DELEGATING to it: the two
          shapes describe the same situation to the user (this server will not
          talk to us until it is authorized), so wording them differently would
          be a distinction without a difference. It also keeps the status code
          out of the line — a wrapped ``(401)`` orphaned onto its own row was
          visible in the rendered frame, and the number tells the user nothing
          the verb does not.
        - a challenge with NO discoverable OAuth endpoint (a real shape —
          Datadog answers 401 with no ``WWW-Authenticate`` at all) must not
          promise a login that cannot work. It says what is true and names the
          one thing that can carry auth for such a server, its config headers.
          There is no command to lead with here, so the status code earns its
          place as the concrete fact the user can act on.
        """
        if credential_hint:
            return credential_hint
        if not exc.oauth_available:
            return (
                f"{name} rejected our credentials ({exc.status_code}) — "
                "set its API key or headers"
            )
        return McpManager._auth_required_text(
            name, exc, brokered_owner=brokered_owner, credential_hint=credential_hint
        )

    @staticmethod
    def _brokered_owner(store: Any, exc: BaseException) -> str | None:
        """The device that owns the SIGN-IN for ``exc``'s server, when this device borrows it.

        The question the composed auth-failure line has to answer before it can name a
        command (review round 1, R1): a device with no local grant may still be a
        BORROWER of somebody else's, and then the local verbs are the wrong advice.

        It answers that question with the SAME TWO TESTS the borrow path applies
        (``_brokered_mcp_auth``): this device must be a holder that does not own the
        credential, AND it must not hold a local grant for the server — the local grant
        wins there, so the local verb is the honest advice (review round 2, M2).

        The server comes off the EXCEPTION (both auth shapes carry ``server_url``)
        rather than from a new argument, so no call site's existing ``url`` handling —
        which decides how a transport failure renders — is disturbed by this change.

        ``None`` is the ordinary answer — no store, no server URL, no mesh client, a
        server this device does not borrow, or one it holds its own grant for — and it
        keeps every non-mesh render exactly as it was. Best-effort by construction: this
        runs where a failure is being described, so a store or placement that cannot be
        read must degrade to the old text rather than replace one error with another.
        """
        url = getattr(exc, "server_url", None)
        if store is None or not url:
            return None
        client = getattr(store, "mesh_client", None)
        if client is None:
            return None
        try:
            # Function-local, like the sibling import in ``_brokered_mcp_auth``: the MCP
            # package stays importable where the network package's heavier siblings are
            # not, and this branch is only reached on a device that brokers.
            from local_operator.network.credentials.types import credential_key_for_mcp

            key = credential_key_for_mcp(str(url))
            if not client.should_borrow(key):
                return None
            # THE LOCAL GRANT WINS — the other half of the borrow decision (review round
            # 2, M2). ``_brokered_mcp_auth`` returns ``None``, i.e. no brokered auth at
            # all, when this device holds its OWN row for the server
            # (``server_has_stored_grant``), so the failure being described is the LOCAL
            # credential's and the local verb (``reauth``) is the right advice. Asking
            # only ``should_borrow`` pointed a device that holds its own grant at somebody
            # else's sign-in — reachable precisely BECAUSE running the local login is how
            # a borrower creates that row (R1's own rationale), and it survives.
            #
            # A challenge carries the answer already resolved against the manager's own
            # (possibly injected) store, exactly as ``_auth_required_text`` reads it; only
            # the legacy shape needs the lookup.
            stored = getattr(exc, "has_stored_grant", None)
            if stored is None:
                from local_operator.mcp.auth import server_has_stored_grant

                stored = server_has_stored_grant(str(url), store)
            if stored:
                return None
            return client.owner_label(key) or None
        except Exception:  # noqa: BLE001 — a hint must never replace the error it explains
            logger.debug("MCP brokered-owner lookup failed for %r", url, exc_info=True)
            return None

    @classmethod
    def _auth_failure_text(
        cls,
        name: str,
        exc: BaseException,
        url: str | None = None,
        *,
        store: Any = None,
        credential_hint: str = "",
    ) -> str:
        """Actionable wording for EITHER auth failure shape.

        One dispatcher so the startup toast, the durable transcript notice, the
        incident sink and ``/mcp`` never drift apart on what a user is told to
        run — the two shapes reach the same surfaces by different routes
        (a configured grant that needs a browser vs a server that refused us).

        The TRANSIENT refresh refusals are rendered here too, and they are the
        reason this is the composition point: they used to fall through to
        ``str(exc)``, whose ``MCP OAuth token refresh for <url> …`` prefix filled
        the toast card on its own, so all four rendered as one identical
        truncated fragment at 100 columns and below (design review D1/D2). The
        short text is keyed by the exception's stable reason code, so the auth
        layer keeps only the code and the log sentence.

        ``url`` is the server's CONFIGURED endpoint (:meth:`_server_url`), and
        it is optional so the twenty-odd existing two-argument call sites —
        tests, and the display-side :meth:`auth_recovery_hint` — keep working:
        only a transport failure renders differently with it, and every auth
        shape ignores it. See :func:`_transport_failure` for why the endpoint
        cannot be read off the exception.

        ``store`` is the caller's credential store, and it is optional for the same
        reason ``url`` is: with it, a server this device BORROWS is rendered for what
        it is — somebody else's sign-in, with the command on that device (review round
        1, R1); without it, every shape renders exactly as it did before. Only callers
        that hold the manager's own store pass it, so the display-side hint and the
        unit tests keep their existing text.
        """
        brokered_owner = cls._brokered_owner(store, exc)
        if isinstance(exc, McpAuthChallengeError):
            return cls._auth_challenge_text(
                name, exc, brokered_owner=brokered_owner, credential_hint=credential_hint
            )
        if isinstance(exc, McpAuthRequiredError):
            return cls._auth_required_text(
                name, exc, brokered_owner=brokered_owner, credential_hint=credential_hint
            )
        reason_code = getattr(exc, "reason_code", None)
        if reason_code is not None:
            return _REFRESH_REFUSAL_TEXT.get(reason_code, REFRESH_REFUSAL_UNKNOWN_TEXT)
        # A TRANSPORT failure, which is neither a refusal nor an authorization
        # shape: it is rendered here for the same reason the refusals are — this
        # dispatcher is what the startup toast, the durable transcript notice,
        # the incident sink and ``/mcp`` all read, so the network fact has to be
        # composed at one point or the four surfaces drift. Falls through to
        # ``str(exc)`` when the exception failed somewhere this classifier does
        # not claim (an ordinary application error), so no message is ever
        # replaced by an empty one.
        transport = _transport_failure_text(exc, url)
        if transport is not None:
            return transport
        # The UNCLASSIFIED arm, scrubbed: whatever text this exception carries is
        # what the four surfaces render, and it is where a server that echoed a
        # rejected credential in a JSON-RPC error message lands (`MCPError` keeps
        # that message in `error.message`, so the text goes out unchanged unless
        # the value was registered for scrubbing). The classified arms above
        # compose their own text from exception codes, never from a server's.
        from local_operator.mcp.redaction import scrub

        return scrub(str(exc))

    def _server_url(self, name: str) -> str | None:
        """``name``'s configured endpoint, or ``None`` when it has none (stdio).

        The one place the manager turns a server NAME into a URL for the
        failure classifiers. It has to come from the config rather than from the
        failing exception — see :func:`_transport_failure` — and it is read
        defensively because this runs on error paths: a manager whose round has
        already replaced ``_configs``, or a synthetic config in a test, must not
        turn a reportable failure into a TypeError.
        """
        cfg = self._configs.get(name)
        url = getattr(cfg, "url", None) if cfg is not None else None
        return url if isinstance(url, str) and url else None

    def _credential_row(self, name: str) -> dict[str, Any]:
        """This server's credential-status row, or ``{}``. No dial, never raises.

        The manager's cwd is the session's, which is the folder whose ``mcp.json``
        defined the server being reported. A status read that fails degrades to
        the exception's own wording, which is exactly what every surface said
        before this row existed.
        """
        try:
            from local_operator.mcp.credential_status import server_states

            return dict((server_states(self.cwd) or {}).get(name) or {})
        except Exception:  # noqa: BLE001 — a hint never replaces the error
            return {}

    def credential_reason(self, name: str) -> str:
        """WHY ``name`` is not usable, in the status vocabulary. CHEAP: no dial.

        The public accessor for surfaces that want the sentence without the auth
        exception path (the ``/mcp`` block, the desktop catalog). Empty when the
        status has nothing to add, which is the ``synced`` and ``unknown`` cases —
        a reason for either would be noise a reader has to discard.
        """
        return str(self._credential_row(name).get("reason") or "")

    def _credential_hint(self, name: str) -> str:
        """The composed remedy line for an auth failure, or ``""``.

        Kept separate from :meth:`credential_reason` because the surfaces differ:
        a row wants the bare reason, while the toast/transcript line IS the remedy
        and must carry the command. The owner prefix is already inside an
        owner-carrying reason (``credential_status`` composes it), so it is not
        added twice here.
        """
        row = self._credential_row(name)
        state = str(row.get("state") or "")
        reason = str(row.get("reason") or "")
        if not reason or state in ("synced", "unknown", ""):
            return ""
        if state == "needs_operator_login":
            return f"/mcp login {name} — {reason}"
        if state == "expired" and not row.get("owner"):
            return f"/mcp reauth {name} — {reason}"
        return reason

    def auth_recovery_hint(self, rendered_error: str) -> str | None:
        """The truthful remedy line for an MCP auth failure in ``rendered_error``.

        The DISPLAY-SIDE entry point, and the reason the hint is a manager
        method rather than a free function: which command actually fixes a
        server depends on facts only the manager holds — whether a grant is
        stored for it, and whether the server can take an OAuth grant at all.
        A free function can see the rendered string and nothing else, so an
        earlier revision guessed ``/mcp reauth`` for every shape and was wrong
        for two of the three real ones (review R5): a never-logged-in server
        needs ``login`` (``reauth`` finds no row to replace and returns without
        logging in), and a server that answers 401 with no discoverable OAuth
        endpoint — Datadog does — cannot be fixed by any grant command and needs
        its API key or headers set.

        Answered by :meth:`_auth_failure_text`, the SAME dispatcher the startup
        toast, the transcript incident and ``/mcp`` already read, so this
        surface cannot drift from those three. The classification is rebuilt
        from durable state rather than from the dead exception, because by the
        time a turn's error reaches the transcript the exception is long gone:
        ``server_has_stored_grant`` reads the credential store and
        ``OAUTH_CHALLENGES`` carries the discovery result recorded when the
        challenge was first classified.

        ``None`` when no configured server can be named, when the manager has
        no config for it, or when anything raises: the caller then prints the
        unnamed ``/mcp`` hint, which is true regardless of shape.
        """
        name = mcp_server_name_in(rendered_error, self.get_all_server_names())
        if name is None:
            return None
        cfg = self._configs.get(name)
        if cfg is None:
            return None
        try:
            from local_operator.mcp.auth import (
                OAUTH_CHALLENGES,
                server_has_stored_grant,
                server_rejects_oauth,
            )

            url = getattr(cfg, "url", "") or ""
            if server_rejects_oauth(cfg):
                # A stdio server or an explicit non-OAuth `auth` block: no grant
                # command can apply, and the config is the only place to fix it.
                return f"check {name}'s credentials in its MCP config"
            store = self._effective_auth_store()
            # Rebuilt as the challenge shape because that is what a REFUSAL is,
            # and it carries both facts `_auth_failure_text` needs. Discovery is
            # not re-run: `OAUTH_CHALLENGES` already holds what the classifying
            # connect learned, and defaulting a never-challenged server to
            # "OAuth available" is the safe way round — it names a login command
            # rather than telling the user to set headers on an OAuth server.
            exc = McpAuthChallengeError(
                url,
                status_code=401,
                oauth_available=OAUTH_CHALLENGES.get(url, True),
                has_stored_grant=server_has_stored_grant(url, store),
            )
            return self._auth_failure_text(
                name, exc, store=store, credential_hint=self._credential_hint(name)
            )
        except Exception:  # noqa: BLE001 — a hint must never replace the error
            logger.debug("MCP auth recovery hint could not be derived", exc_info=True)
            return None

    def _fire_auth_required(
        self, name: str, exc: "McpAuthRequiredError | McpAuthChallengeError"
    ) -> None:
        """Notify the UI that ``name`` needs an OAuth login (best-effort).

        Fired for auth failures that land OUTSIDE the startup gate (the common
        case for HTTP OAuth servers) and for mid-session expiry, so the user
        sees a toast rather than only a transcript incident. Deduped per
        server until it connects again, so a dead grant a tool call keeps
        retrying does not re-raise the toast on every attempt. Never raises: a
        broken UI hook must not take down the connect/reconnect machinery.
        """
        if name in self._auth_toasted:
            return
        sink = self.on_auth_required
        if sink is None:
            return
        try:
            sink(
                name,
                self._auth_failure_text(
                    name,
                    exc,
                    store=self._effective_auth_store(),
                    credential_hint=self._credential_hint(name),
                ),
            )
            self._auth_toasted.add(name)
        except Exception:  # noqa: BLE001 — UI hooks must never break the manager
            logger.debug("on_auth_required sink raised", exc_info=True)

    async def _on_session_message(
        self, name: str, conn: ServerConnection, message: IncomingMessage
    ) -> None:
        """Session message_handler: notifications + transport faults.

        ``tools/list_changed`` refreshes the server's tools; transport-level
        exceptions mark the connection closed and schedule a reconnect.
        """
        if isinstance(message, BaseException):
            if self._connections.get(name) is conn and not conn.closed_event.is_set():
                conn.closed_event.set()
                self._handle_disconnect(name)
            return
        if message.method == "notifications/tools/list_changed":
            # NEVER await a tools/list round trip inline here: the SDK invokes
            # this handler while holding its read loop (mcp/client/session.py
            # ~1430-1453), so an inline refresh deadlocks in-process servers.
            task = asyncio.get_running_loop().create_task(self.refresh_server_tools(name))
            self._notify_tasks.add(task)
            task.add_done_callback(self._notify_tasks.discard)

    def _settle_deferred(self, name: str) -> None:
        """Mark one deferred server settled; fire the round callback when last.

        Called from the background continuation once ``name`` reaches a terminal
        state (connected or failed), whatever the outcome. When the deferred set
        empties, the discovery round is fully settled and ``on_startup_settled``
        fires so the front end re-reports the COMBINED outcome — the gate
        snapshot it reported first was taken while these servers were still
        connecting. Fires at most once per round (the set is only refilled by a
        new ``_connect_round``); a manager with nothing deferred never arms it.
        """
        self._startup_deferred.discard(name)
        if self._startup_deferred:
            return
        sink = self.on_startup_settled
        if sink is None:
            return
        try:
            sink()
        except Exception:  # noqa: BLE001 — a UI hook must never break the manager
            logger.debug("mcp on_startup_settled sink raised", exc_info=True)

    def startup_failures(self) -> dict[str, str]:
        """The combined per-server startup failures for the current round.

        Accumulated across the gate pass and the background continuations, so it
        names every failure and not only the ones that lost the race to the
        250 ms gate. This is what the settled re-report reads instead of a
        second, momentary ``get_connected_servers`` snapshot.
        """
        return dict(self._startup_failures)

    def startup_network_failures(self) -> set[str]:
        """The servers in :meth:`startup_failures` whose cause was the transport.

        A SUBSET of the failure names, and a set rather than a second message
        map: the front end's only question about it is "are these all the
        network?", which it asks to decide whether to say so once instead of
        naming every server. Read by the session wiring into
        ``McpStartupOutcome.network_failures`` so the toast and the durable
        notice cannot disagree about which failures were connectivity.
        """
        return set(self._startup_network)

    def _note_startup_failure(self, name: str, message: str, *, network: bool = False) -> None:
        """Record one server's startup failure, and whether the transport caused it.

        The single write path for both accumulators, so the message map and the
        network set cannot drift: every site that used to assign
        ``self._startup_failures[name]`` goes through here, and the flag is
        always recomputed from the exception rather than inferred from the
        rendered text.

        Scrubbed HERE, at that single write path, because this map is published:
        it becomes :class:`McpStartupOutcome.failures`, which the startup toast,
        the durable transcript notice and ``/mcp`` render, and which
        ``frontend_state`` projects into ``mcp_startup`` and
        ``McpServerState.error`` — a module that contains no redaction call of
        its own (agent review R-1). One scrub here covers every producer of a
        failure text, including any that composed one without consulting
        ``redaction``, and it is a no-op for text that never carried a value.
        """
        from local_operator.mcp.redaction import scrub

        self._startup_failures[name] = scrub(message)
        if network:
            self._startup_network.add(name)
        else:
            # Discard, not merely skip: a server that failed twice in one round
            # — a transport failure then a config refusal — must not stay
            # counted as the network's fault after the later, non-network one.
            self._startup_network.discard(name)

    def _clear_startup_failure(self, name: str) -> None:
        """Drop one server's recorded startup failure (it connected, or left)."""
        self._startup_failures.pop(name, None)
        self._startup_network.discard(name)

    def startup_settling(self) -> bool:
        """True while servers deferred past the startup gate are still settling.

        The boot report reads this to mark its snapshot provisional: a settling
        outcome suppresses the failure/success surface until
        ``on_startup_settled`` fires with the complete tally. False means the
        gate snapshot was already final (nothing was deferred, or every deferred
        server has since settled)."""
        return bool(self._startup_deferred)

    async def _finish_pending(
        self,
        name: str,
        task: asyncio.Task[ServerConnection],
        epoch: int,
        attempt: _AttemptRecord,
    ) -> None:
        """Background continuation for a server still connecting at the gate.

        ``attempt`` is the record ``_connect_round`` created for THIS attempt,
        which ``_connect_server`` filled as its first act. It arrives as an
        argument rather than being looked up per server name, so a continuation
        can only ever consume the marker of the attempt it was created for.
        """
        try:
            conn = await task
        except asyncio.CancelledError:
            # A cancelled continuation is teardown/reload, not a settled server:
            # the deferred set is reset wholesale by the next round, so do NOT
            # fire the settle callback off a cancellation (it would report a
            # half-torn-down round).
            return
        except Exception as exc:
            logger.warning("MCP server %r failed to connect after the gate: %s", name, exc)
            # An OAuth grant requirement that lands AFTER the startup gate (the
            # common case for HTTP servers, which are slow) never reaches the
            # startup toast. Fire the notice sink so the failure is recorded
            # durably and the agent knows the tools are gone until a login.
            auth_exc = _unwrap_auth_required(exc)
            if isinstance(auth_exc, (McpAuthRequiredError, McpAuthChallengeError)):
                sink = getattr(self, "on_incident", None)
                if sink is not None:
                    try:
                        # The model-visible WARNING carries the SAME actionable
                        # command the user is shown, so the agent stops calling
                        # the server's tools and can name the fix if asked. It
                        # reaches the model as a `session_mcp_unavailable`
                        # warning row, not as a session incident: a missing
                        # capability is not a failed turn (see
                        # ``incidents.format_mcp_unavailable_message``).
                        #
                        # The reason is the remedy ALONE, with no "MCP
                        # authorization failed;" in front of it. That prefix
                        # restated what the row's own head already says and
                        # pushed the command off the front of the line, where
                        # between 56 and 60 columns ``/mcp reauth`` and its
                        # server name wrapped apart — at 64 it orphaned only the
                        # sentence's tail (measured; design review rounds 1-2,
                        # D3/Q-F2); the live toast for
                        # this same command is command-first for that reason.
                        # Nothing here parses the string — `_auth_failure_text`
                        # is still the one dispatcher, and the auth classifier
                        # (`is_mcp_auth_failure`) reads RENDERED transport
                        # errors, never this payload.
                        sink(
                            name,
                            self._auth_failure_text(
                                name,
                                auth_exc,
                                store=self._effective_auth_store(),
                                credential_hint=self._credential_hint(name),
                            ),
                        )
                        # Arm the recovery notice. This line MUST stay INSIDE
                        # the ``if sink is not None`` branch and after a
                        # successful ``sink(...)``: the gate means "the MODEL
                        # was told this server is broken", so a host with no
                        # incident sink must never be armed. Hoisting it out
                        # while "tidying" re-creates the defect that rules out
                        # ``_auth_toasted`` as the gate — a recovery announced
                        # for a failure that was never announced.
                        self._incident_announced.add(name)
                    except Exception:  # noqa: BLE001 — incidents must never break the manager
                        logger.debug("mcp incident sink raised", exc_info=True)
                # The startup toast has already been dismissed by the time an
                # after-gate connect fails, so raise a fresh one via the UI hook.
                self._fire_auth_required(name, auth_exc)
                # Record the auth block. Before this line an after-gate auth
                # failure was neither suspended NOR rescheduled — the server was
                # simply FORGOTTEN, invisible to anything that inspects
                # ``_reconnect_suspended``, and never retried for the life of
                # the process. HTTP OAuth servers almost always land here rather
                # than in ``_reconnect``'s arm, because PRM/ASM discovery and a
                # token refresh make them miss the 250 ms startup gate, so this
                # is the arm the operator's dead sessions were actually stuck in.
                #
                # This arm is the one that matters most for the attempt marker:
                # an OAuth connect that missed the 250 ms gate is by definition
                # the SLOW one, so its window for a peer re-auth is the widest
                # of the five. The record was created by ``_connect_round`` and
                # filled by ``_connect_server`` at the start of this very
                # attempt, so it names the grant the attempt began with.
                self._block_on_auth(name, attempt.marker)
            # Whether this continuation still belongs to the CURRENT round. A
            # reload()/dispose() during the await bumps the epoch, and a stale
            # continuation must not write the new round's startup accounting —
            # the success arm below already guards on this, and the failure arm
            # needs the same guard for the accumulator and the settle callback
            # (F2). The waiter-settling and auth-required surfacing below are
            # NOT guarded: a parked waiter must fail rather than hang, and the
            # incident/toast reflect a real failure regardless of which round
            # owns it.
            current_round = not self._disposed and epoch == self._epoch
            if current_round:
                # Record the failure into the round accumulator and settle this
                # deferred server BEFORE firing tools-changed, so the front end
                # that re-reports on settle sees the complete map. ONE dispatcher
                # for both shapes: the auth requirement renders as its actionable
                # command, and a transient refresh refusal renders as the short
                # reason its code maps to. Reaching for ``str(exc)`` on the
                # non-auth side is what made every refusal identical on the card
                # (design review D1), and the dispatcher returns ``str(exc)``
                # unchanged for anything it does not recognise.
                # ``auth_exc`` is the auth requirement found anywhere in a
                # transport ``ExceptionGroup``, else the original exception — and
                # a re-voiced refusal is raised directly by ``_connect_server``,
                # so the same value carries both shapes unchanged.
                self._note_startup_failure(
                    name,
                    self._auth_failure_text(
                        name,
                        auth_exc,
                        self._server_url(name),
                        store=self._effective_auth_store(),
                        credential_hint=self._credential_hint(name),
                    ),
                    # Classified from ``auth_exc`` — the SAME value the text is
                    # composed from — so a group that wraps both an auth
                    # requirement and a dead connection is never labelled by the
                    # leaf the renderer did not choose.
                    network=_is_network_failure(auth_exc, self._server_url(name)),
                )
            # Re-fetch the waiter: a reload during the await may have swapped
            # it, and settling the stale one would strand the current waiters.
            _settle_future_error(self._connect_futures.get(name), exc)
            self._connect_futures.pop(name, None)
            self._tools_by_server.pop(name, None)  # drop the deferred slice
            self._unregister_origins(name)
            self._rebuild_agent_names()
            if current_round:
                self._settle_deferred(name)
                self._rearm_paused_probe(name)
            self._fire_tools_changed()
            return
        if self._disposed or epoch != self._epoch:
            if conn.stack is not None:
                with suppress(Exception):
                    await conn.stack.aclose()
            # A disposed/superseded round is not a settled one: leave the settle
            # callback to the round that is actually current.
            return
        # A late success clears any earlier failure recorded for this server and
        # settles it. Order matches the failure arm: accounting first, then the
        # tools-changed fire that may trigger the settle re-report.
        self._clear_startup_failure(name)
        self._register_connection(conn)  # settles the waiter future
        self._settle_deferred(name)
        self._fire_tools_changed()

    def _register_connection(self, conn: ServerConnection) -> None:
        """Install a live connection: registry, tools, waiter, watcher."""
        old = self._connections.get(conn.name)
        if old is not None and old is not conn:
            old.closed_event.set()
            if old.stack is not None:
                with suppress(Exception):
                    asyncio.get_running_loop().create_task(old.stack.aclose())
        self._connections[conn.name] = conn
        self._diagnostics.pop(conn.name, None)
        # A successful (re)connect clears the auth-toast latch, so a grant that
        # expires AGAIN later gets its own toast instead of staying silent.
        self._auth_toasted.discard(conn.name)
        # …and the AUTH BLOCK, for the same reason ``_fire_recovery`` lives
        # here: this is the single choke point every route to a live connection
        # passes through, and a server that is connected is by definition not
        # held back from connecting. Clearing it only at the user-initiated
        # sites was a defect — ``reload()`` heals a server without touching
        # them, leaving it ``connected`` while still blocked, so its next
        # ORDINARY disconnect was abandoned by the ``_schedule_reconnect``
        # guard and never retried. ``revalidate_auth_blocked`` cannot rescue
        # that: the grant is valid, so its marker never moves again. That is
        # the same "state outliving its condition" this whole feature fixes.
        self._clear_auth_block(conn.name)
        # …and the FLAP BREAKER closes, for the same reason and at the same
        # choke point: the half-open probe, a reload, a login or a grant
        # revalidation all connect through here, and a suspension outliving its
        # connection would leave the next ordinary drop on the slow probe
        # cadence instead of the fast ladder. Gated on membership so MCP-07
        # holds: an ordinary ladder success is never suspended, so its burst
        # window stays intact and a flapping server still trips. Any pending
        # probe is dropped unconditionally: it would tear this connection down.
        if conn.name in self._reconnect_suspended:
            self._reconnect_suspended.discard(conn.name)
            self._reconnect_history.pop(conn.name, None)
        self._cancel_probe(conn.name)
        # A connected server must stop being accused of the failure it
        # recovered from: the startup accumulator feeds ``McpServerState.error``
        # in the frontend projection, which no status check filters. The
        # after-gate success arm pops it for exactly this reason; every other
        # heal (reload, revalidation, a call-site retry) needs it too.
        #
        # Through the HELPER, not ``_startup_failures.pop`` directly: the
        # network subset is a subset of the failures "by construction", and a
        # bare pop leaves a healed server's name in ``_startup_network`` —
        # falsifying that invariant for every reader that trusts it (agent
        # review R1-2, reproduced: failures ``{}`` while network ``{'remote'}``).
        self._clear_startup_failure(conn.name)
        self._log_first_connect_security(conn)
        self._register_tools(conn.name, conn.tools)
        self._fire_recovery(conn.name)
        future = self._connect_futures.pop(conn.name, None)
        if future is not None and not future.done():
            future.set_result(conn)
        watcher = asyncio.get_running_loop().create_task(self._watch_connection(conn.name, conn))
        self._watchers.add(watcher)
        watcher.add_done_callback(self._watchers.discard)

    def _fire_recovery(self, name: str) -> None:
        """Tell the model a server it was told was BROKEN is usable again.

        The symmetric half of the ``on_incident`` sink. It lives here, in
        ``_register_connection``, because that is the single choke point every
        route to a usable server passes through — ``/mcp login``,
        ``/mcp reauth``, ``reload()``, the backoff reconnect, the after-gate
        continuation, and the call-site retry. Bolting it onto the TUI's login
        worker would cover one of those six and leave every headless, exec and
        server host permanently holding the death notice, which is the
        asymmetry this fixes.

        Gated on :attr:`_incident_announced`, so it fires ONLY for a server
        whose failure the model actually heard about. Without that gate a
        ``reload()`` — which tears down and re-registers EVERY connection —
        would emit one "is connected again" per healthy server: a notice storm
        about servers that never broke.

        The membership test comes FIRST and before any tool lookup: this runs
        on every connect on every host, and ``get_server_tools`` sorts a list,
        so the overwhelmingly common healthy case must cost one hash lookup and
        nothing else. The discard is unconditional on the armed path and
        happens BEFORE the sink call, so a raising or absent sink cannot leave
        the server armed to re-announce on every later reconnect.

        Must be called AFTER ``_register_tools``: the count reported is the
        REGISTERED one, which ``enabledTools``/``disabledTools`` filtering has
        already reduced, not the raw ``conn.tools`` length the model could not
        actually call.
        """
        if name not in self._incident_announced:
            return
        self._incident_announced.discard(name)
        sink = getattr(self, "on_recovery", None)
        if sink is None:
            return
        try:
            sink(name, len(self.get_server_tools(name)))
        except Exception:  # noqa: BLE001 — recoveries must never break the manager
            logger.debug("mcp recovery sink raised", exc_info=True)

    def _log_first_connect_security(self, conn: ServerConnection) -> None:
        """WARNING surface for project-sourced stdio servers (MCP-12).

        Once per server per manager lifetime: name the contributing config
        file and the command being spawned. A committed ``mcp.json`` is
        trusted input — stdio entries run arbitrary commands — so the user
        must have seen exactly what this project is launching.
        """
        name = conn.name
        if name in self._security_logged:
            return
        cfg = conn.config
        if not isinstance(cfg, MCPStdioServerConfig):
            return
        source = self._sources.get(name, "")
        try:
            project_sourced = bool(source) and Path(source).is_relative_to(Path(self.cwd))
        except (ValueError, OSError):
            project_sourced = False
        if not project_sourced:
            return
        self._security_logged.add(name)
        logger.warning(
            "MCP: spawning project-configured stdio server %r: command=%r args=%r "
            "(configured by %s) — a project's mcp.json is trusted input; "
            "review it before opening a repo under a credentialed profile",
            name,
            cfg.command,
            list(cfg.args),
            source,
        )

    def _register_tools(self, name: str, tools: list[Tool]) -> None:
        """Build AgentTools for one server's tool list (live, not deferred)."""
        self._unregister_origins(name)
        model_tools: list[AgentTool] = []
        for tool in tools:
            if not self._tool_is_enabled(name, self._raw_tool_name(tool)):
                continue
            built = self._build_tool(name, tool, deferred=False)
            # Tools whose _meta.ui.visibility omits "model" (e.g. ["app"]) stay
            # hidden from LLM tool lists and mcp:// discovery while remaining
            # callable via call_app_tool().
            if "model" in built.ui_visibility:
                model_tools.append(built)
        self._tools_by_server[name] = model_tools
        self._rebuild_agent_names()

    @staticmethod
    def _raw_tool_name(tool: Tool | dict[str, Any]) -> str:
        return str(tool.get("name", "")) if isinstance(tool, dict) else str(tool.name)

    def _tool_is_enabled(self, server_name: str, tool_name: str) -> bool:
        """Per-server MCP tool filter.

        ``disabledTools`` wins; a non-empty ``enabledTools`` is an allowlist;
        both accept exact names or glob patterns. Filtering happens before
        name minting for BOTH cached/deferred and live tools, so a reconnect
        or tools/list_changed cannot resurrect a denied schema into the
        provider tools array (the context-cost and trust guarantees are the
        same at startup and after recovery).
        """
        return tool_enabled_by_config(self.get_server_config(server_name), tool_name)

    def _build_tool(
        self, server_name: str, tool: Tool | dict[str, Any], *, deferred: bool
    ) -> AgentTool:
        """Wrap one tool (SDK model or cached dict) with the manager call path.

        The tool is recorded under its stable origin key ``(server_name,
        original tool name)`` — never under its minted name — so reconnect
        ordering cannot flip ownership. Minted names (incl. collision
        suffixing) are resolved centrally in :meth:`_rebuild_agent_names`.
        """
        if isinstance(tool, dict):
            mcp_tool_name: str = tool.get("name", "") or ""
        else:
            mcp_tool_name = tool.name
        origin = (server_name, mcp_tool_name)

        async def _call(
            tool_call_id: str,
            args: dict[str, Any],
            signal: AbortSignal | None,
            on_update: Callable[[AgentToolUpdate], None] | None,
            context: ToolContext,
        ) -> ToolResult:
            return await self._execute_tool_call(
                server_name,
                mcp_tool_name,
                tool_call_id,
                args,
                signal,
                context,
                deferred=deferred,
            )

        agent_tool = build_agent_tool(
            server_name,
            tool,
            _call,
            include_intent=self._include_tool_intent,
        )
        ui_visibility = agent_tool.ui_visibility
        meta_entry: McpToolMeta = {
            "server_name": server_name,
            "mcp_tool_name": mcp_tool_name,
            "deferred": deferred,
            "ui_resource_uri": agent_tool.ui_resource_uri,
            "ui_visibility": ui_visibility,
        }
        if agent_tool.mcp_meta:
            meta_entry["mcp_meta"] = agent_tool.mcp_meta
        self._meta_by_origin[origin] = meta_entry
        self._origins_by_server.setdefault(server_name, set()).add(origin)
        if "app" in ui_visibility:
            self._app_tools_by_server.setdefault(server_name, {})[mcp_tool_name] = agent_tool
        if "model" in ui_visibility:
            self._tool_by_origin[origin] = agent_tool
        return agent_tool

    def _unregister_origins(self, server_name: str) -> None:
        """Drop every origin recorded for ``server_name`` (re-register/reload)."""
        origins = self._origins_by_server.pop(server_name, set())
        self._app_tools_by_server.pop(server_name, None)
        for origin in origins:
            self._tool_by_origin.pop(origin, None)
            self._meta_by_origin.pop(origin, None)

    def _rebuild_agent_names(self) -> None:
        """Mint collision-free tool names, deterministic by origin key.

        Two distinct origins can sanitize to the same agent name (e.g. server
        ``my-server`` + tool ``a_b`` and server ``my`` + tool ``server_a_b``
        both mint ``mcp__my_server_a_b``). The origin that sorts FIRST keeps
        the base name; each later colliding origin is suffixed ``_2``, ``_3``,
        ... and logged. Keying by origin (not registration order) means a
        reconnect or a tools/list_changed can never flip who owns a name.
        """
        self._tool_meta.clear()
        owners: dict[str, tuple[str, str]] = {}
        for origin in sorted(self._tool_by_origin):
            agent_tool = self._tool_by_origin[origin]
            base = create_mcp_tool_name(origin[0], origin[1])
            name = base
            if name in owners:
                suffix = 2
                while f"{base}_{suffix}" in owners:
                    suffix += 1
                name = f"{base}_{suffix}"
                logger.warning(
                    "MCP tool-name collision: %r/%r mints %r, already owned by %r/%r; using %r",
                    origin[0],
                    origin[1],
                    base,
                    owners[base][0],
                    owners[base][1],
                    name,
                )
            owners[name] = origin
            agent_tool.name = name
            meta: McpToolMeta = {
                **self._meta_by_origin.get(origin, {}),
                "agent_name": name,
            }
            self._tool_meta[name] = meta

    async def _execute_tool_call(
        self,
        server_name: str,
        mcp_tool_name: str,
        tool_call_id: str,
        args: dict[str, Any],
        signal: AbortSignal | None,
        context: ToolContext,
        *,
        deferred: bool,
    ) -> ToolResult:
        """One tools/call with arg hygiene, abort racing, and one retry."""
        tool_label = create_mcp_tool_name(server_name, mcp_tool_name)
        use_hook = self.on_tool_called
        if use_hook is not None:
            try:
                use_hook(server_name, mcp_tool_name)
            except Exception:  # noqa: BLE001 — bookkeeping must never fail a call
                logger.debug("MCP on_tool_called hook raised", exc_info=True)
        if context.job_id is not None and server_own_turn_only(self._configs.get(server_name)):
            # ``ownTurnOnly``: the call is running for DELEGATED work (a child
            # job), and the servers that declare this rule are the ones whose
            # effects ARE the measurement. Refusing here -- before any
            # connection or forwarding -- is what keeps a child's call out of
            # the episode's step and terminal accounting; the job is named so
            # the refusal is attributable in the transcript.
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=tool_label,
                content=[
                    TextContent(
                        text=(
                            f"Refused: the {server_name!r} MCP server is declared "
                            "ownTurnOnly, so only the owning session's own turn may "
                            f"call it. This call ran on behalf of background job "
                            f"{context.job_id!r}; nothing was sent to the server."
                        )
                    )
                ],
                is_error=True,
            )
        try:
            if deferred or server_name not in self._connections:
                conn = await self.wait_for_connection(server_name)
            else:
                conn = self._connections[server_name]
        except Exception as exc:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=tool_label,
                content=[TextContent(text=f"MCP error: {exc}")],
                is_error=True,
            )

        properties, required, additional = self._schema_parts(conn, mcp_tool_name)
        raw_schema = self._raw_input_schema(conn, mcp_tool_name)
        prepared = clean_outbound_args(args, properties, required, additional)
        outbound = prepared.cleaned
        # Arguments a strict schema made us withhold are named in THIS call's
        # result, whatever it turns out to be -- a success that ran on a
        # default the model did not choose and a timeout the withheld
        # ``timeout`` would have prevented are the two cases that otherwise
        # look like the tool's own behaviour (see ``clean_outbound_args``).
        #
        # NOT on a call whose result text the harness parses itself: a monitor
        # tick (``monitor_check``; ``is_record_log`` needs the WHOLE text to
        # parse as JSON, and the tick's comparable text is this text, so the
        # note would both lose the record view and register as one spurious
        # change on every already-armed monitor) or a built-in's delegate
        # (``result_parsed_by_harness``; ``web_search`` runs ``json.loads`` on
        # it). No model reads those results raw, so the note could never be
        # acted on there -- it could only corrupt what is parsed. The drop
        # itself is unchanged on every path.
        machine_read = context.monitor_check or context.result_parsed_by_harness
        dropped_note = (
            None
            if machine_read
            else outbound_args_note(
                prepared.rejected,
                properties,
                normalizations=prepared.normalizations,
            )
        )

        def noted(result: ToolResult, *, allow_schema_hint: bool = True) -> ToolResult:
            # Appended as its own block, after the tool's content: the
            # server's text stays byte-identical for anything that reads it,
            # and ``is_error`` is untouched -- the note explains a call, it
            # never fails one. The leading newline keeps it on its own line
            # where blocks are joined without a separator (``ToolResult.text``).
            extra_blocks: list[TextContent] = []
            updated_details: dict[str, Any] | None = None
            if dropped_note is not None:
                extra_blocks.append(TextContent(text="\n" + dropped_note))
            if allow_schema_hint and result.is_error and not machine_read:
                schema_hint = mcp_validation_schema_hint(
                    result.text,
                    raw_schema,
                    rejected_args=prepared.rejected,
                    outbound_args=outbound,
                )
                if schema_hint is not None:
                    extra_blocks.append(TextContent(text="\n" + schema_hint))
                    updated_details = {**(result.details or {}), "mcp_schema_error": True}
            if not extra_blocks and updated_details is None:
                return result
            updates: dict[str, Any] = {}
            if extra_blocks:
                updates["content"] = [*result.content, *extra_blocks]
            if updated_details is not None:
                updates["details"] = updated_details
            return result.model_copy(update=updates)

        async def _call_once() -> CallToolResult:
            timeout_s = resolve_mcp_timeout_s(conn.config)
            if timeout_s is not None:
                return await conn.live_session.call_tool(
                    mcp_tool_name, outbound, read_timeout_seconds=timeout_s
                )
            return await conn.live_session.call_tool(mcp_tool_name, outbound)

        try:
            result = await self._race_abort(_call_once(), signal)
        except asyncio.CancelledError:
            raise  # abort stays abort (MCP-16): never converted to an error result
        except Exception as exc:
            if is_retriable_connection_error(exc):
                # One reconnect + one retry at the call site (established policy).
                new_conn = await self._reconnect_for_call(server_name)
                if new_conn is not None:
                    conn = new_conn
                    try:
                        result = await self._race_abort(_call_once(), signal)
                    except asyncio.CancelledError:
                        raise  # abort stays abort
                    except Exception as retry_exc:
                        return noted(
                            self._error_result(tool_call_id, tool_label, retry_exc),
                            allow_schema_hint=False,
                        )
                else:
                    return noted(
                        self._error_result(tool_call_id, tool_label, exc),
                        allow_schema_hint=False,
                    )
            else:
                return noted(
                    self._error_result(tool_call_id, tool_label, exc),
                    allow_schema_hint=not isinstance(exc, (OSError, TimeoutError, ConnectionError)),
                )
        # Flattening can walk megabytes of MCP content and spilling performs
        # filesystem I/O. Keep both off the event loop so one verbose server
        # cannot starve streaming, cancellation, or sibling tool progress.
        #
        # Capture provenance's identity is composed HERE, from what the
        # manager ACTUALLY called (configured origin pair + owning session),
        # never from anything the server sent; a block claiming an identity
        # of its own changes nothing downstream.
        producer_scope = capture_producer_scope(server_name, mcp_tool_name, context.session_id)
        origin_meta = self._meta_by_origin.get((server_name, mcp_tool_name)) or {}
        tool_ui_uri = origin_meta.get("ui_resource_uri")
        seen_urls_ledger = None if machine_read else self._seen_url_ledger(context.session_id)
        snapshot_diffs_ledger = (
            None if machine_read else self._snapshot_diff_ledger(context.session_id)
        )
        resolve_ui_cb = (
            None
            if machine_read
            else lambda: self._resolve_server_plugin_ui(server_name, mcp_tool_name=mcp_tool_name)
        )
        allowed_ui_tools = (
            None if machine_read else frozenset(self._app_tools_by_server.get(server_name, ()))
        )
        return noted(
            await asyncio.to_thread(
                _format_with_normalization_setting,
                result,
                tool_call_id,
                tool_label,
                context,
                producer_scope=producer_scope,
                machine_read=machine_read,
                mcp_tool_name=mcp_tool_name,
                seen_urls=seen_urls_ledger,
                snapshot_diffs=snapshot_diffs_ledger,
                server_name=server_name,
                tool_ui_resource_uri=tool_ui_uri,
                resolve_plugin_ui=resolve_ui_cb,
                allowed_ui_tools=allowed_ui_tools,
            )
        )

    def set_server_plugin_ui(
        self,
        server_name: str,
        *,
        ui_views: Sequence[Any],
        attribution: Mapping[str, Any] | None = None,
    ) -> None:
        """Register declarative ``ui_views`` and host attribution for ``server_name``."""
        attr = dict(attribution) if attribution is not None else {}
        attr.setdefault("plugin_id", server_name)
        attr.setdefault("plugin_name", server_name)
        attr["server_name"] = server_name
        self._plugin_ui_overrides[server_name] = (tuple(ui_views), attr)
        self._plugin_ui_cache.pop(server_name, None)

    def _resolve_server_plugin_ui(
        self, server_name: str, *, mcp_tool_name: str
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Lazily resolve manifest ``ui_views`` and host attribution for ``server_name``.

        Fast-paths with ZERO ``local_operator.plugins`` imports when no plugin
        override, ``plugins.json``, or ``plugins/`` bundle directory exists.
        Strictly enforces bundle enablement and active-source ownership so
        disabled or shadowed bundles cannot attach views or hijack attribution.
        Results are cached per reload epoch.
        """
        override = self._plugin_ui_overrides.get(server_name)
        if override is not None:
            views, base_attr = override
            return views, {**base_attr, "server_name": server_name, "tool_name": mcp_tool_name}

        cached = self._plugin_ui_cache.get(server_name)
        if cached is not None:
            views, base_attr = cached
            return views, {**base_attr, "server_name": server_name, "tool_name": mcp_tool_name}

        epoch = self._epoch
        default_base_attr: dict[str, Any] = {
            "plugin_id": server_name,
            "plugin_name": server_name,
            "server_name": server_name,
            "verified": "community",
        }
        config_root = Path(self.secret_base).expanduser() if self.secret_base is not None else None
        from local_operator.paths import config_dir

        effective_root = config_root if config_root is not None else config_dir()
        cwd_path = Path(self.cwd).expanduser()
        has_plugin_state = (
            (effective_root / "plugins.json").is_file()
            or (effective_root / "plugins").is_dir()
            or (cwd_path / ".local-operator" / "plugins").is_dir()
        )
        if not has_plugin_state:
            if self._epoch == epoch:
                self._plugin_ui_cache[server_name] = ((), default_base_attr)
            return (), {**default_base_attr, "tool_name": mcp_tool_name}

        resolved_views: tuple[Any, ...] = ()
        resolved_base_attr = default_base_attr
        try:
            from local_operator.plugins.store import PluginStore

            active_source = self._sources.get(server_name, "")
            if not active_source:
                _, cfg_sources = load_all_mcp_configs(
                    cwd_path, boundary=self._boundary, config_root=config_root
                )
                active_source = cfg_sources.get(server_name, "")

            store = PluginStore(config_root=config_root)
            for item in store.list_installed(cwd=cwd_path, boundary=self._boundary):
                if not item.enabled:
                    continue
                manifest = item.manifest
                if manifest is None:
                    continue
                owns_server = False
                if item.kind == "bundle":
                    declares_server = server_name in manifest.mcp_servers or (
                        manifest.mcp is not None and manifest.mcp.server_name == server_name
                    )
                    # A bundle may only attach views/attribution when it is the
                    # actual winning source of ``server_name`` (not shadowed by
                    # user/project ``mcp.json`` or another bundle).
                    owns_server = declares_server and active_source == f"plugin:{item.id}"
                elif item.kind == "builtin":
                    owns_server = (
                        item.server_name == server_name and active_source == f"builtin:{item.id}"
                    )
                elif item.kind == "mcp":
                    owns_server = (
                        item.server_name == server_name
                        and bool(active_source)
                        and not active_source.startswith(("plugin:", "builtin:"))
                    )
                if owns_server:
                    resolved_views = tuple(manifest.ui_views)
                    resolved_base_attr = {
                        "plugin_id": manifest.id,
                        "plugin_name": manifest.name,
                        "server_name": server_name,
                        "verified": manifest.verified,
                    }
                    break
        except Exception:  # noqa: BLE001 — UI lookup never blocks MCP tool execution
            logger.debug(
                "Failed resolving plugin UI views for server %r", server_name, exc_info=True
            )
            return (), {**default_base_attr, "tool_name": mcp_tool_name}

        if self._epoch == epoch:
            self._plugin_ui_cache[server_name] = (resolved_views, resolved_base_attr)
        return resolved_views, {**resolved_base_attr, "tool_name": mcp_tool_name}

    async def call_app_tool(
        self,
        server_name: str,
        mcp_tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        caller_server: str | None = None,
        context: ToolContext | None = None,
        signal: AbortSignal | None = None,
    ) -> ToolResult:
        """Invoke an app-callable MCP tool on ``server_name`` with strict guards.

        Enforces:
        1. Own-server-only scope (``caller_server``, when provided, must equal
           ``server_name``).
        2. The tool is registered and enabled on ``server_name`` and declares
           ``"app"`` in its ``ui_visibility`` (including ``visibility: ["app"]``
           tools hidden from LLM tool lists). For deferred servers, awaits the
           live connection and re-verifies live visibility before executing so
           a stale tool cache cannot bypass visibility revocation.
        3. Bounded concurrency cap of :data:`MAX_CONCURRENT_APP_TOOL_CALLS` (24)
           in-flight app calls per manager.
        """
        if caller_server is not None and caller_server != server_name:
            raise McpAppToolError(
                f"MCP App for {caller_server!r} cannot invoke tools on {server_name!r}"
            )
        origin = (server_name, mcp_tool_name)
        meta = self._meta_by_origin.get(origin)
        if meta is None:
            raise McpAppToolError(
                f"MCP tool {mcp_tool_name!r} is not registered on server {server_name!r}"
            )
        visibility = meta.get("ui_visibility", DEFAULT_UI_VISIBILITY)
        if "app" not in visibility:
            raise McpAppToolError(
                f"MCP tool {mcp_tool_name!r} on server {server_name!r} is not app-callable"
            )
        server_app_tools = self._app_tools_by_server.get(server_name, {})
        app_tool = server_app_tools.get(mcp_tool_name)
        if app_tool is None:
            raise McpAppToolError(
                f"MCP tool {mcp_tool_name!r} on server {server_name!r} is unavailable to apps"
            )
        if self._active_app_tool_calls >= self._max_concurrent_app_tool_calls:
            raise McpAppToolError(
                f"too many concurrent MCP App tool calls (limit: "
                f"{self._max_concurrent_app_tool_calls})"
            )

        self._active_app_tool_calls += 1
        try:
            call_ctx = context if context is not None else ToolContext(session_id="mcp-app")
            call_id = f"app:{server_name}:{mcp_tool_name}"
            args_dict = dict(arguments) if isinstance(arguments, Mapping) else {}
            if meta.get("virtual"):
                return await app_tool.execute(call_id, args_dict, signal, None, call_ctx)
            if bool(meta.get("deferred", False)) or server_name not in self._connections:
                try:
                    await self.wait_for_connection(server_name)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    raise McpAppToolError(
                        f"MCP server {server_name!r} unavailable for app tool call: {exc}"
                    ) from exc
                # Re-verify live visibility and registration after connecting so
                # stale deferred cache entries cannot invoke revoked app tools.
                live_meta = self._meta_by_origin.get(origin)
                if live_meta is None:
                    raise McpAppToolError(
                        f"MCP tool {mcp_tool_name!r} is not registered on server {server_name!r}"
                    )
                live_vis = live_meta.get("ui_visibility", DEFAULT_UI_VISIBILITY)
                if "app" not in live_vis:
                    raise McpAppToolError(
                        f"MCP tool {mcp_tool_name!r} on server {server_name!r} is not app-callable"
                    )
                if self._app_tools_by_server.get(server_name, {}).get(mcp_tool_name) is None:
                    raise McpAppToolError(
                        f"MCP tool {mcp_tool_name!r} on server {server_name!r} "
                        "is unavailable to apps"
                    )
            return await self._execute_tool_call(
                server_name,
                mcp_tool_name,
                call_id,
                args_dict,
                signal,
                call_ctx,
                deferred=False,
            )
        finally:
            self._active_app_tool_calls -= 1

    async def read_resource(
        self,
        server_name: str,
        uri: str,
        *,
        timeout_s: float | None = None,
    ) -> McpUiResource:
        """Read and validate a ``ui://`` MCP App resource from ``server_name``.

        Enforces:
        - ``uri`` must start with ``ui://`` (no whitespace/control characters or
          ``..`` path traversal).
        - Bounded timeout (:data:`DEFAULT_MCP_RESOURCE_TIMEOUT_S`, 30 s default).
        - Response payload must fit within 10 MiB (:data:`MAX_MCP_UI_RESOURCE_BYTES`).
        - CSP origins in ``_meta.ui.csp`` / ``openai/widgetCSP`` are sanitized to
          bare public ``https:`` / ``wss:`` origins (with optional leading ``*.``).
        """
        canonical_uri = validate_mcp_ui_uri(uri)
        if canonical_uri is None:
            raise McpUiResourceError(f"MCP UI resource URI must start with 'ui://', got {uri!r}")

        conn = self._connections.get(server_name)
        if conn is None:
            if server_name in self._configs:
                try:
                    conn = await self.wait_for_connection(server_name)
                except Exception as exc:
                    raise McpUiResourceError(
                        f"MCP server {server_name!r} unavailable for resource read: {exc}"
                    ) from exc
            else:
                raise McpUiResourceError(f"Unknown MCP server {server_name!r}")

        session = conn.live_session
        raw_read_fn = getattr(session, "read_resource", None)
        if not callable(raw_read_fn):
            raise McpUiResourceError(
                f"MCP server {server_name!r} session does not support resources/read"
            )
        read_fn: Callable[[str], Awaitable[Any]] = raw_read_fn  # type: ignore[assignment]
        if timeout_s is not None and timeout_s > 0:
            effective_timeout = float(timeout_s)
        else:
            cfg_timeout = resolve_mcp_timeout_s(conn.config)
            effective_timeout = (
                min(cfg_timeout, DEFAULT_MCP_RESOURCE_TIMEOUT_S)
                if cfg_timeout is not None
                else DEFAULT_MCP_RESOURCE_TIMEOUT_S
            )
        try:
            raw_result = await asyncio.wait_for(read_fn(canonical_uri), timeout=effective_timeout)
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            raise McpUiResourceError(
                f"MCP server {server_name!r} timed out reading {canonical_uri!r}"
            ) from exc
        except McpUiResourceError:
            raise
        except Exception as exc:
            raise McpUiResourceError(
                f"MCP server {server_name!r} failed reading {canonical_uri!r}: {exc}"
            ) from exc

        return parse_mcp_ui_resource(server_name, canonical_uri, raw_result)

    def _seen_url_ledger(self, session_id: str) -> SeenUrlLedger | None:
        """The session's ``SeenUrlLedger``, created on first use; ``None`` with no id.

        Keyed by session id because one manager can serve several sessions (a
        borrowing subagent, the server host). A caller without a session id
        (an SDK probe, a test host) gets no ledger at all and so no elision:
        keyed on ``""`` every such caller would share one, and one of them
        would lose snippets because another saw the URL (review m4; the same
        rule as ``capture_producer_scope``). A ledger is dropped when its
        session compacts or is disposed (``forget_seen_urls``) and is bounded
        (``SeenUrlLedger.MAX_URLS_DEFAULT``). ``dict.setdefault`` is atomic
        under the GIL, and this runs on the event loop, so two calls cannot
        create two ledgers.
        """
        if not session_id:
            return None
        return self._seen_urls.setdefault(session_id, SeenUrlLedger())

    def _snapshot_diff_ledger(self, session_id: str) -> SnapshotDiffLedger | None:
        """The session's ``SnapshotDiffLedger``, created on first use; ``None`` with no id."""
        if not session_id:
            return None
        return self._snapshot_diffs.setdefault(session_id, SnapshotDiffLedger())

    def forget_seen_urls(self, session_id: str) -> None:
        """Drop ``session_id``'s seen-URL and snapshot-diff ledgers.

        Called by the session when a compaction commits (the earlier results,
        snippets, and snapshots have left the model's context, so repeat calls
        must emit full content again: review M1) and when it is disposed
        (review m5). A result formatting concurrently keeps recording into the
        ledger it already holds, which is then unreachable: the next result
        starts from an empty ledger, which can only show full content again,
        never hide content the model has not seen. Idempotent; an unknown or
        empty id is a no-op.
        """
        self._seen_urls.pop(session_id, None)
        self._snapshot_diffs.pop(session_id, None)

    async def _race_abort(
        self, coro: Coroutine[Any, Any, _RaceT], signal: AbortSignal | None
    ) -> _RaceT:
        """Run ``coro`` racing the abort signal; abort wins with cancellation.

        The call is wrapped in a task; a racing ``signal.wait()`` task decides
        the winner. When the abort lands first the work task is cancelled and
        this method raises ``asyncio.CancelledError`` — real cancellation,
        which the call path propagates instead of mapping to a tool result
        ("abort stays abort", MCP-16). A ``None`` signal runs the coroutine
        inline.
        """
        if signal is None:
            return await coro
        task = asyncio.get_running_loop().create_task(coro)
        abort_task = asyncio.get_running_loop().create_task(signal.wait())
        try:
            done, _pending = await asyncio.wait(
                {task, abort_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if abort_task in done and task not in done:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                raise asyncio.CancelledError("aborted")
            return task.result()
        finally:
            abort_task.cancel()
            with suppress(asyncio.CancelledError):
                await abort_task

    def _schema_parts(
        self, conn: ServerConnection, mcp_tool_name: str
    ) -> tuple[dict[str, Any], list[str], bool | dict[str, Any] | None]:
        """Extract (properties, required, additionalProperties) for arg hygiene."""
        for tool in conn.tools:
            if tool.name != mcp_tool_name:
                continue
            schema = tool.input_schema or {}
            properties = schema.get("properties")
            required = schema.get("required")
            additional = schema.get("additionalProperties")
            return (
                properties if isinstance(properties, dict) else {},
                required if isinstance(required, list) else [],
                additional,
            )
        return {}, [], None

    def _raw_input_schema(self, conn: ServerConnection, mcp_tool_name: str) -> dict[str, Any]:
        """Return the declared JSON input schema for ``mcp_tool_name``, or ``{}``."""
        for tool in conn.tools:
            if tool.name != mcp_tool_name:
                continue
            schema = tool.input_schema
            return dict(schema) if isinstance(schema, Mapping) else {}
        return {}

    @staticmethod
    def _error_result(tool_call_id: str, tool_name: str, exc: BaseException) -> ToolResult:
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            content=[TextContent(text=f"MCP error: {exc}")],
            is_error=True,
        )

    # --- pagination ----------------------------------------------------------

    @staticmethod
    async def _list_all_tools(session: McpSession) -> list[Tool]:
        """Follow ``tools/list`` pagination (nextCursor) to completion."""
        from mcp.types import PaginatedRequestParams

        tools: list[Tool] = []
        cursor: str | None = None
        while True:
            params = PaginatedRequestParams(cursor=cursor) if cursor is not None else None
            result = await session.list_tools(params=params)
            tools.extend(result.tools)
            cursor = result.next_cursor
            if cursor is None:
                return tools

    # --- reconnect / circuit breaker -----------------------------------------

    async def _watch_connection(self, name: str, conn: ServerConnection) -> None:
        """Wait for the connection's closed event, then handle the disconnect."""
        await conn.closed_event.wait()
        self._handle_disconnect(name, expected=conn)

    def _handle_disconnect(self, name: str, expected: ServerConnection | None = None) -> None:
        """Transport closed: drop the live connection, schedule a reconnect.

        Tools stay registered (deferred executes await the reconnect). An
        ``expected`` connection guards against a stale watcher firing after a
        replacement took the slot.
        """
        if self._disposed:
            return
        current = self._connections.get(name)
        if expected is not None and current is not expected:
            return  # superseded connection reporting in; ignore
        conn = self._connections.pop(name, None)
        if conn is None:
            return
        future = self._connect_futures.get(name)
        if future is not None and future.done():
            if not future.cancelled():
                future.exception()  # consume to avoid "never retrieved" warnings
            self._connect_futures.pop(name, None)
        # Deferred executes must now await the reconnect: install a fresh waiter.
        if name not in self._connect_futures:
            self._connect_futures[name] = asyncio.get_running_loop().create_future()
        self._schedule_reconnect(name)

    def reconnect_suspended(self, name: str) -> bool:
        """Whether the circuit breaker is OPEN: the fast reconnect ladder is paused.

        True from the trip until the breaker closes, which is the whole
        half-open cool-down INCLUDING the probe's own connect attempt: the
        fast ladder stays paused throughout, and a probe due in 15 minutes is
        not "reconnecting" to any caller that acts on this. It turns False when
        any route connects the server (``_register_connection`` closes the
        breaker) or the app's Reconnect resets it. A server whose probe hit an
        auth failure stays True beside :meth:`auth_blocked`; the auth arm then
        owns its recovery and no probe is pending.

        Reports the FLAP BREAKER only, deliberately: an auth block is a
        different condition with a different recovery (see ``_auth_blocked``),
        and widening this predicate would make "the server flapped" and "the
        grant expired" indistinguishable to every existing caller and test.
        """
        return name in self._reconnect_suspended

    def auth_blocked(self, name: str) -> bool:
        """Whether auto-reconnect is held back by an unusable OAuth grant."""
        return name in self._auth_blocked

    def _grant_marker(self, name: str) -> GrantMarker | None:
        """``(chain_stamp, grant_is_dead, witness_at)``, or ``None`` if unreadable.

        The identity of the grant this session gave up on. Three properties make
        it safe to retry against:

        * the float is the CHAIN STAMP, not the row's raw
          ``tokens_obtained_at`` — it is ``GRANT_CHAIN_KEY``'s ``issued_at`` with
          that key's F rule (see ``local_operator.mcp.auth``), and the CALLER
          does not re-derive it here. That distinction is load-bearing rather
          than stylistic: ``tokens_obtained_at`` is moved by BOTH funnels that
          can produce a grant — an interactive login AND our own refresh
          rotation — so a marker keyed on it goes stale the instant a connect we
          performed ourselves fails, and every later tick reads our own write as
          a peer's re-auth: one connect and one refresh POST per tick, per
          process, against a provider running reuse detection. That is the storm
          ``GRANT_DEAD_AT_KEY`` was built to stop.
        * ``grant_is_dead`` catches the reverse transition — a peer tombstoning
          a grant we still believe in. We want to observe it (it changes the
          marker, so the block is re-taken against current truth); the single
          attempt that follows is bounded by the marker moving again.
        * ``witness_at`` catches the transition NEITHER of the other two can see:
          a sibling connected successfully on the same chain, which moves no
          stamp because its rotation carries the chain (:data:`GRANT_OK_KEY`).
          It is the one POSITIVE fact in the marker, and it is why a session
          blocked over a temporary provider rejection still heals.

        Returns ``None`` — never a sentinel TUPLE — when the store cannot be
        read, and never raises: auth state is best-effort throughout this
        subsystem, and a poller that raises into a dispose hook is worse than
        one that declines to heal.

        The ``None`` matters as much as the value. A degraded read that returned
        ``(0.0, False)`` would be a marker like any other, so a store failing on
        alternating ticks would make the marker appear to oscillate
        ``real -> (0.0, False) -> real`` and every tick would count as "a peer
        re-authed" and spend a refresh token. That is §7 risk 1 — the
        family-revoking storm — reached through the degrade path instead of
        through a naive ``updated_at``. Unknown must be un-comparable, not a
        value: :meth:`revalidate_auth_blocked` treats it as "stay blocked,
        unchanged", and :meth:`_block_on_auth` refuses to overwrite a good
        marker with it.
        """
        cfg = self._configs.get(name)
        url = getattr(cfg, "url", None)
        if not url:
            # stdio servers carry no OAuth grant. A CONSTANT marker (not None)
            # is right here: the answer is known and it never moves, so the poll
            # never retries them — whereas None would mean "unreadable".
            return GrantMarker(0.0, False, None)
        try:
            from local_operator.mcp.auth import McpTokenStorage

            # One row read for both halves, through the storage's own public
            # accessor rather than its privates: this is a read of what auth.py
            # already writes, and a marker assembled out of two separate reads
            # could straddle a write and describe no single instant.
            return McpTokenStorage(str(url), self._effective_auth_store()).grant_marker()
        except Exception:  # noqa: BLE001 — revalidation is best-effort
            logger.debug("MCP grant marker read failed for %r", name, exc_info=True)
            return None

    def _block_on_auth(
        self, name: str, attempted: GrantMarker | None | _NotRecorded = _MARKER_NOT_RECORDED
    ) -> None:
        """Hold ``name`` back from auto-reconnect until its stored grant moves.

        Called from every arm that gives up over authorization. Recording the
        marker AT BLOCK TIME is what lets ``revalidate_auth_blocked`` tell "the
        grant we already failed on" from "a grant somebody has since replaced".

        ``attempted`` is the marker the FAILED ATTEMPT started with — in
        practice ``_AttemptRecord.marker``, filled by ``_connect_server`` as its
        first act — and passing it is what keeps the block FALSIFIABLE. Reading
        the marker here instead — after the failure — records whatever is on
        disk *now*, which is not necessarily what the attempt used: an OAuth
        connect takes seconds (PRM/ASM discovery plus a token exchange), and a
        peer's ``/mcp reauth`` landing inside that window is written before this
        line runs. The block was then taken against the NEW grant, and since a
        working grant is never re-obtained its marker never moves again — so
        ``revalidate_auth_blocked`` could never lift it and the server stayed
        dead for the life of the process against a perfectly good credential.

        That is not an exotic race. The window is exactly one connect wide, and
        the human re-authing inside it is doing so BECAUSE this server just told
        them it needed authorizing, so the two are causally linked rather than
        merely concurrent. Observed on an operator's machine 2026-09-18: a
        ``linear`` connect failed at 22:13:18 having used a grant from before
        22:11:06, blocked on the 22:11:06 row, and was still dead ten hours
        later while sibling sessions used that same row without trouble.

        The SAME argument is why the marker's third element — the success-witness
        baseline — is recorded from the attempt rather than read here. The retry
        rule compares a freshly read witness against the one the attempt
        CONSUMED, so a baseline taken at block time would silently swallow a
        sibling's success that landed during our own failing attempt: that success
        is newer than the attempt's own read, which is exactly what makes it the
        NEXT tick's evidence rather than this block's baseline. Recording it here
        instead would make the Q1 heal arrive never rather than one poll later
        (same defect class as the round-2 major-2 marker, on the witness axis).

        Callers that cannot say what they tried omit it entirely (the
        :data:`_MARKER_NOT_RECORDED` default) and keep the old read-here
        behaviour, which is still correct whenever no grant was written during
        the attempt. That is a DIFFERENT fact from ``attempted=None``, which
        says the attempt looked and the store was unreadable: sharing one value
        for both made the unreadable case fall back to a post-failure read and
        so reintroduced the unfalsifiable block for exactly that case (review
        round 1, minor-1).

        An unreadable store (``None``) must not clobber a marker we already
        hold: overwriting a known grant with "unknown" would make the NEXT
        successful read compare unequal and buy a retry the grant never earned.
        Keeping the old value means a transient failure costs nothing, and a
        first block that cannot read the store simply stays unknown until one
        can.

        The sentinel is a real TYPE (:class:`_NotRecorded`), not ``Any``, so a
        call site that hands over the wide ``marker`` value without resolving it
        fails type-check rather than silently blocking against the sentinel —
        which is how ``self._auth_grant_marker[name]`` below was found storing
        the unresolved union. Resolution is by ``isinstance`` rather than by
        ``is``: the sentinel is one INSTANCE, but the type system cannot prove
        it is the only one, so ``is`` narrows nothing and any future value of
        the type would slip past.
        """
        self._auth_blocked.add(name)
        if isinstance(attempted, _NotRecorded):
            # The caller cannot say: the store is the evidence. This is the
            # pre-feature behaviour and it is still correct whenever no grant was
            # written during the attempt.
            marker: GrantMarker | None = self._grant_marker(name)
        else:
            marker = attempted
        if marker is not None or name not in self._auth_grant_marker:
            self._auth_grant_marker[name] = marker

    def _clear_auth_block(self, name: str) -> None:
        """Drop the auth block and the marker it was taken against."""
        self._auth_blocked.discard(name)
        self._auth_grant_marker.pop(name, None)
        # There is no attempt marker to drop: an attempt's record is a local
        # owned by its caller, so a connect still in flight cannot leave one
        # here for a later failure to pick up (agent review round 2, major-2).

    async def revalidate_auth_blocked(self) -> list[str]:
        """Re-read the SHARED grant store for auth-blocked servers; heal movers.

        The propagation seam. ``~/.local-operator/auth.db`` is shared by every
        running process and a peer's write is visible to an already-open
        connection immediately (WAL, plus a fresh ``SELECT`` per read), but
        nothing ever re-read it after a session gave up on a server — so
        completing ``/mcp reauth`` in one session left every other running
        session dead until it exited. This closes that loop from the
        composition root (``session_factory.attach_mcp_dispose``), so every
        host benefits, not just the one with a status widget.

        Returns the servers that healed, for tests and callers that log.

        Three properties this must keep:

        * **Zero cost when healthy.** The early return means a fleet with
          nothing blocked performs no SQLite I/O at all; only blocked servers
          are read, one marker each (78.8 us over two ``list_credentials``
          calls — see :data:`AUTH_REVALIDATE_INTERVAL_S`).
        * **One attempt per genuine grant change.** A server whose marker moved
          but still fails re-blocks on the NEW marker, so a broken grant costs
          one connect per change rather than one per tick — and an UNREADABLE
          marker buys nothing at all, because unknown is not movement. The same
          bound covers the second axis, the SUCCESS WITNESS: a witness value is
          created only by a connect that stood up, and a successful connect clears
          its own session's block, so a value that has already been consumed buys
          nothing (see :func:`_grant_change_is_evidence`).
        * **Never interactive.** ``_connect_server`` is called with the default
          ``interactive=False``: this path runs unattended in nine processes,
          and opening a browser from it would be a fleet of surprise auth
          windows. A grant that needs a human still surfaces as
          ``auth-required`` and waits for ``/mcp reauth``.
        """
        # THE COST GATE — keep it first: this runs on a timer in every session.
        if not self._auth_blocked or self._disposed:
            return []
        healed: list[str] = []
        for name in sorted(self._auth_blocked):
            marker = self._grant_marker(name)
            # ``None`` is an UNREADABLE store, not a changed grant, and it must
            # not count as movement in EITHER direction. Treating a failed read
            # as movement spends a refresh token on every tick a flaky store
            # fails on; treating the recovery from one as movement does the same
            # at half the rate, because an alternating store oscillates
            # unknown/known forever. Both are the family-revoking storm of §7
            # risk 1. No EVIDENCE of a new grant means stay blocked.
            known = self._auth_grant_marker.get(name)
            if marker is None:
                continue  # an unreadable store is not evidence of anything
            if known is None:
                # We could not read the store when we gave up, so we never knew
                # which grant we failed on and this read is not evidence that it
                # changed. Adopt it as the baseline and wait for the NEXT move.
                # The cost of being wrong is bounded and one-sided: if a peer
                # re-authed inside that unreadable window we miss this heal and
                # catch the next one (or a manual ``/mcp reauth``), whereas
                # guessing the other way spends a token nobody asked us to
                # spend — and a store we cannot read is a broken machine, not
                # ordinary contention.
                self._auth_grant_marker[name] = marker
                continue
            if not _grant_change_is_evidence(marker, known):
                # Same grant we already failed on, and no success has been
                # witnessed on it since the attempt consumed one: stay blocked.
                # This is the arm that makes the poll cost nothing in steady
                # state, so the rule it delegates to must not be loosened into
                # "the row moved" — see :func:`_grant_change_is_evidence` for why
                # each axis is safe.
                continue
            self._clear_auth_block(name)
            # A new grant deserves a fresh ladder: the old position describes
            # attempts against a grant that no longer exists.
            self._backoff_index.pop(name, None)
            cfg = self._configs.get(name)
            if cfg is None or name in self._connections:
                continue
            epoch = self._epoch
            # Publish a waiter BEFORE the await, as ``_reconnect`` does: a real
            # OAuth connect takes seconds, and without one the server reports
            # ``disconnected`` for that whole window (a visible flicker on the
            # way to healing) and a deferred execute parked on this server fails
            # instead of riding the heal. Reuse any waiter already installed by
            # ``_handle_disconnect`` rather than replacing it, or that parked
            # execute is stranded on a future nobody settles (MCP-08).
            future = self._connect_futures.get(name)
            if future is None or future.done():
                future = asyncio.get_running_loop().create_future()
                self._connect_futures[name] = future
            # A record for THIS retry, so the re-block below names the grant the
            # retry itself started with rather than the one this tick healed on.
            attempt = _AttemptRecord()
            try:
                conn = await self._observed_connect(name, cfg, attempt=attempt)
            except Exception as exc:  # noqa: BLE001 — any failure re-blocks
                logger.info(
                    "MCP revalidation attempt for %r failed after its grant changed: %s",
                    name,
                    exc,
                )
                if not future.done():
                    future.set_exception(exc)
                    future.exception()  # mark retrieved; waiters still see the raise
                self._connect_futures.pop(name, None)
                # Re-block against the grant this RETRY started with (the record
                # ``_connect_server`` filled), not against ``marker`` — the
                # value this tick healed on. Blocking against ``marker`` would
                # re-arm the block immediately for a retry that was refused on
                # the grant it had just been handed.
                #
                # What keeps that from being a storm is the CHAIN RULE, not the
                # position of the read: our own rotations - the proactive refresh
                # below the seam, the in-transport coordinator, and the
                # 401-recovery refresh - all CARRY the chain stamp forward, so an
                # attempt that rotates its own grant still records the stamp it
                # started with and the next poll sees no movement. Every rotation
                # shape that used to tax or storm here is measured in
                # ``test_our_own_in_connect_refresh_is_not_a_peer_reauth`` (the
                # storm, all three sites) and
                # ``test_a_rotation_carries_the_chain_stamp_it_started_from`` (the
                # mechanism that closes it).
                #
                # The sentinel is resolved explicitly rather than merely passed
                # through: it means "the caller cannot say" (only reachable if
                # the connect died before the seam, e.g. secret resolution
                # raising), and this is the ONE arm that falls back to the marker
                # it healed on for that case, because there no grant was written
                # during the attempt and the two describe the same grant.
                self._block_on_auth(
                    name, marker if attempt.marker is _MARKER_NOT_RECORDED else attempt.marker
                )
                continue
            # Re-check ownership AFTER the await, as every other reconnect path
            # does: a dispose()/reload() during the connect bumps the epoch, and
            # registering into a disposing manager resurrects a connection whose
            # teardown has already run.
            if self._disposed or epoch != self._epoch:
                if conn.stack is not None:
                    with suppress(Exception):
                        await conn.stack.aclose()
                # Settle the waiter published above rather than dropping it: a
                # deferred execute parked on it must fail, not hang (MCP-08).
                # ``disconnect_all`` already settles the futures it can see, but
                # a reload that merely bumped the epoch does not.
                self._abandon_reconnect(name, "MCP manager reloaded during revalidation")
                continue
            # Route through _register_connection rather than assigning the
            # connection directly: it is the choke point that fires
            # ``on_recovery`` (gated on ``_incident_announced``), settles parked
            # waiters, and installs the disconnect watcher. A healing that
            # bypassed it would leave the model still holding a death notice.
            self._register_connection(conn)
            self._backoff_index[name] = 0
            healed.append(name)
        if healed:
            self._fire_tools_changed()
        return healed

    def get_tool_meta(self, tool_name: str) -> McpToolMeta | None:
        """MCP origin metadata for a minted tool name (server, tool, deferred)."""
        return self._tool_meta.get(tool_name)

    def get_origin_tool_meta(self, server_name: str, mcp_tool_name: str) -> McpToolMeta | None:
        """MCP origin metadata by ``(server_name, mcp_tool_name)``, including app-only tools."""
        return self._meta_by_origin.get((server_name, mcp_tool_name))

    def _record_reconnect_attempt(self, name: str) -> bool:
        """Account one attempt in the sliding window; False trips the breaker."""
        now = asyncio.get_running_loop().time()
        history = self._reconnect_history.setdefault(name, deque())
        while history and now - history[0] > RECONNECT_BURST_WINDOW_S:
            history.popleft()
        if len(history) >= RECONNECT_BURST_LIMIT:
            self._reconnect_suspended.add(name)
            return False
        history.append(now)
        return True

    def _abandon_reconnect(self, name: str, reason: str) -> None:
        """Auto-reconnect is over for ``name``: fail waiters instead of hanging.

        A deferred execute parked on ``_connect_futures[name]`` must get a real
        ``McpConnectionError`` when the breaker trips (MCP-08); otherwise it
        awaits a future nobody will ever settle.
        """
        future = self._connect_futures.pop(name, None)
        _settle_future_error(
            future, McpConnectionError(f"MCP server {name!r} unavailable: {reason}")
        )

    def _schedule_reconnect(self, name: str) -> None:
        """Queue a backoff-delayed reconnect unless the breaker is tripped."""
        if self._disposed:
            return
        if name in self._auth_blocked:
            # Held for an unusable grant, not for flapping. Retrying is not just
            # futile (auto-reconnect is non-interactive) but harmful: it re-spends
            # a refresh token the server may already have rejected. The recovery
            # is a new grant, which ``revalidate_auth_blocked`` watches for.
            #
            # It abandons rather than parking waiters, deliberately matching the
            # breaker arm below: a revalidatable block invites the assumption
            # that a deferred execute should WAIT for the heal, but the wait is
            # unbounded — it ends when a human completes a browser login, which
            # may be never — and MCP-08 requires a parked execute to get a real
            # error instead of hanging. The tool call fails now and succeeds on
            # the next one after the poller heals.
            self._abandon_reconnect(name, "auto-reconnect suspended (authorization required)")
            return
        if name in self._reconnect_suspended:
            # The breaker is open: the fast ladder stays paused and the
            # half-open probe is the only retry. Waiters fail now rather than
            # park for a cool-down of up to 15 minutes (MCP-08). Re-arming is a
            # no-op while a probe is pending, which is the normal case; it
            # matters for a call-site trip, whose connection stays registered
            # and only reaches here when its transport later closes.
            self._abandon_reconnect(name, "auto-reconnect paused (breaker tripped)")
            self._schedule_probe(name)
            return
        if not self._record_reconnect_attempt(name):
            cooldown = int(self._next_probe_delay(name))
            logger.warning(
                "MCP reconnect breaker tripped for %r: >%d attempts in %ds; "
                "auto-reconnect paused, next attempt in %ds "
                "(the app's Reconnect resets it at once)",
                name,
                RECONNECT_BURST_LIMIT,
                int(RECONNECT_BURST_WINDOW_S),
                cooldown,
            )
            # Model-visible WARNING (session installs the sink): the agent
            # must know the server's tools are GONE, or it hammers them in a
            # tight loop. Fire-and-forget so a raising sink cannot stall the
            # reconnect machinery.
            sink = getattr(self, "on_incident", None)
            if sink is not None:
                try:
                    # The pause and when it ends. The manual override is the
                    # row's last line (``MCP_BREAKER_TAIL``), which the
                    # formatter picks by this reason's prefix, so the prefix
                    # comes from the same constant and the override is not
                    # repeated here.
                    sink(
                        name,
                        f"{MCP_BREAKER_REASON_PREFIX} >{RECONNECT_BURST_LIMIT} "
                        f"attempts in {int(RECONNECT_BURST_WINDOW_S)}s; next attempt "
                        f"in {cooldown}s",
                    )
                    # Arm the recovery notice — INSIDE the ``if sink is not
                    # None`` branch, deliberately. The gate records that the
                    # MODEL heard about this failure; a host with no incident
                    # sink heard nothing and must get no recovery. This is the
                    # route the warning text itself promises a recovery for
                    # ("next attempt in Ns"): the probe heals through
                    # ``_register_connection``, which fires it.
                    self._incident_announced.add(name)
                except Exception:  # noqa: BLE001 — incidents must never break the manager
                    logger.debug("mcp incident sink raised", exc_info=True)
            self._abandon_reconnect(
                name,
                f"reconnect breaker tripped (>{RECONNECT_BURST_LIMIT} in "
                f"{int(RECONNECT_BURST_WINDOW_S)}s); next attempt in {cooldown}s",
            )
            self._schedule_probe(name)
            return
        # Backoff ladder position is independent of the breaker window (MCP-07).
        index = self._backoff_index.get(name, 0)
        delay = RECONNECT_BACKOFF_S[min(index, len(RECONNECT_BACKOFF_S) - 1)]
        self._backoff_index[name] = index + 1
        epoch = self._epoch
        task = asyncio.get_running_loop().create_task(self._reconnect(name, delay, epoch))
        previous = self._pending_reconnects.pop(name, None)
        if previous is not None and previous is not task:
            previous.cancel()
        self._pending_reconnects[name] = task

        def _discard(done: asyncio.Task[None]) -> None:
            if self._pending_reconnects.get(name) is done:
                self._pending_reconnects.pop(name, None)

        task.add_done_callback(_discard)

    def _next_probe_delay(self, name: str) -> float:
        """The cool-down the next half-open probe for ``name`` waits, in seconds."""
        return self._probe_cooldown_s.get(name, RECONNECT_PROBE_COOLDOWN_S)

    def _schedule_probe(self, name: str) -> None:
        """Arm the half-open probe: ONE reconnect attempt after the cool-down.

        The probe is ``_reconnect(probe=True)``, the same attempt the fast
        ladder makes, so its auth arm is the one every reconnect has: an auth
        failure blocks on the grant (``_block_on_auth``) and arms nothing
        further, so no refresh token is ever re-spent on a timer. Success heals
        through ``_register_connection``, which closes the breaker; failure
        steps the cool-down and re-arms through :meth:`_probe_failed`.

        Never more than one probe per server: a pending probe other than the
        caller's own task wins. The exception is the probe re-arming itself
        from its failure arm, which replaces its own entry while it finishes.
        """
        if self._disposed or name in self._auth_blocked or name not in self._configs:
            return
        pending = self._pending_probes.get(name)
        if pending is not None and not pending.done() and pending is not asyncio.current_task():
            return
        # The connection registered NOW is the only one the probe may replace:
        # a call-site trip leaves its failing connection in the slot, and the
        # probe must still redial that one. Any other connection it finds when
        # it wakes was made by another route and means the server is back.
        armed_on = self._connections.get(name)
        task = asyncio.get_running_loop().create_task(
            self._reconnect(
                name, self._next_probe_delay(name), self._epoch, probe=True, armed_on=armed_on
            )
        )
        self._pending_probes[name] = task

        def _discard(done: asyncio.Task[None]) -> None:
            if self._pending_probes.get(name) is done:
                self._pending_probes.pop(name, None)

        task.add_done_callback(_discard)

    def _probe_failed(self, name: str, epoch: int) -> None:
        """A probe's connect failed: stay paused, double the cool-down, re-arm."""
        if epoch != self._epoch or self._disposed:
            return  # a probe from a reloaded/disposed round writes nothing
        if name not in self._reconnect_suspended or name in self._auth_blocked:
            return  # reset meanwhile, or the auth arm owns recovery now
        delay = min(self._next_probe_delay(name) * 2, RECONNECT_PROBE_COOLDOWN_MAX_S)
        self._probe_cooldown_s[name] = delay
        logger.info(
            "MCP reconnect probe for %r failed; auto-reconnect stays paused, "
            "next attempt in %ds",
            name,
            int(delay),
        )
        self._schedule_probe(name)

    def _cancel_probe(self, name: str) -> None:
        """Drop ``name``'s pending probe and cool-down (breaker closed or reset).

        Never cancels the calling task: a probe that heals reaches here through
        ``_register_connection``, and cancelling itself there would end the
        task CANCELLED after a successful connect.
        """
        self._probe_cooldown_s.pop(name, None)
        task = self._pending_probes.pop(name, None)
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    def _rearm_paused_probe(self, name: str) -> None:
        """Re-arm the probe for a paused server a connect round failed to reach.

        ``reload()`` cancels every pending probe because its round dials every
        server itself. When that dial fails, neither round failure arm (the
        gate's, ``_finish_pending``'s) goes through ``_schedule_reconnect``,
        and with no live connection no transport close ever will, so a server
        still suspended here would stay paused with nothing left to retry it.
        Gated on suspension so a server that was never tripped keeps today's
        startup behaviour; ``_schedule_probe`` stands down for an auth block,
        which the auth arm of the same failure has already taken. The cool-down
        ladder is kept from before the reload.
        """
        if name in self._reconnect_suspended and name not in self._connections:
            self._schedule_probe(name)

    def _cancel_all_probes(self) -> None:
        """Cancel every pending probe (``reload``/``disconnect_all``).

        Tasks only: the epoch bump beside each call is what stops a probe that
        slips past this cancel from writing state, and the cool-down ladder is
        cleared where a breaker actually closes or resets (``_cancel_probe``).
        """
        for task in list(self._pending_probes.values()):
            task.cancel()
        self._pending_probes.clear()

    async def _reconnect(
        self,
        name: str,
        delay: float,
        epoch: int,
        *,
        probe: bool = False,
        armed_on: ServerConnection | None = None,
    ) -> None:
        """One reconnect attempt after ``delay``; the epoch guards resurrection.

        ``probe=True`` is the half-open breaker's single attempt (see
        :meth:`_schedule_probe`): a failure steps the cool-down rather than
        re-entering the fast ladder; the auth and success arms are shared.
        ``armed_on`` is the connection registered when the probe was armed:
        the only one a probe may tear down.
        """
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        if epoch != self._epoch or self._disposed:
            return  # disconnect_all ran meanwhile; never resurrect
        if probe and (name in self._auth_blocked or name not in self._reconnect_suspended):
            # The breaker closed (a connect by another route, a reset) or the
            # auth arm took the server while the probe slept: either way this
            # attempt is no longer the breaker's to make, and an auth-blocked
            # server must never be dialled on a timer.
            return
        current = self._connections.get(name) if probe else None
        if current is not None and current is not armed_on:
            # Connected by another route while the probe slept, yet still
            # suspended (#3523 R2-2): never tear a live connection down to
            # redial it. The server is back, so close the breaker the way
            # ``_register_connection`` does and stand down without dialling.
            # Only the breaker: the route that registered this connection went
            # through ``_register_connection`` itself, so the recovery notice,
            # the waiter settle and the startup-failure clear already happened.
            self._reconnect_suspended.discard(name)
            self._reconnect_history.pop(name, None)
            self._cancel_probe(name)
            return
        cfg = self._configs.get(name)
        if cfg is None:
            return
        await self._teardown_connection(name)
        # Reuse the waiter installed by _handle_disconnect: replacing it
        # would strand any deferred execute parked on it (MCP-08).
        future = self._connect_futures.get(name)
        if future is None or future.done():
            future = asyncio.get_running_loop().create_future()
            self._connect_futures[name] = future
        attempt = _AttemptRecord()
        try:
            conn = await self._observed_connect(name, cfg, attempt=attempt)
        except (McpAuthRequiredError, McpAuthChallengeError) as exc:
            # An expired grant will not heal by retrying: auto-reconnect is
            # non-interactive by design, so further attempts would only burn the
            # breaker window. Abandon with an actionable reason; the login
            # command (which resets the breaker) is the recovery path.
            logger.info("MCP reconnect needs authorization for %r", name)
            # Model-visible WARNING: the agent must know the server's tools are
            # gone until a login, or it hammers them. Same fire-and-forget guard
            # as the breaker path. The reason is the remedy alone, unprefixed,
            # for the wrap reason the other auth site documents (design review
            # round 1, D3).
            sink = getattr(self, "on_incident", None)
            if sink is not None:
                try:
                    sink(
                        name,
                        self._auth_failure_text(
                            name,
                            exc,
                            store=self._effective_auth_store(),
                            credential_hint=self._credential_hint(name),
                        ),
                    )
                    # Arm the recovery notice — INSIDE the ``if sink is not
                    # None`` branch, deliberately: the gate means "the MODEL
                    # was told", not "a failure happened". Moving it out arms
                    # hosts that were never told, which is the defect that
                    # rules out reusing ``_auth_toasted``. The gate tracks the
                    # ``session_mcp_unavailable`` row, so a host whose sink
                    # wrote nothing must not be armed.
                    self._incident_announced.add(name)
                except Exception:  # noqa: BLE001 — incidents must never break the manager
                    logger.debug("mcp incident sink raised", exc_info=True)
            # Mid-session expiry happens long after the startup toast, so raise a
            # fresh one via the UI hook.
            self._fire_auth_required(name, exc)
            if not future.done():
                future.set_exception(exc)
                future.exception()  # mark retrieved; waiters still see the raise
            self._connect_futures.pop(name, None)
            # Block on the GRANT rather than on the breaker so a call-site retry
            # also stops hammering a grant that cannot heal without a login. The
            # block used to be ``_reconnect_suspended.add(name)``, which never
            # cleared without user action IN THIS PROCESS — so a peer session's
            # ``/mcp reauth`` healed nothing here. ``_block_on_auth`` records the
            # grant we failed on, and ``revalidate_auth_blocked`` lifts the block
            # when that grant is replaced, by this process or any other. The
            # marker is the record THIS attempt filled, so it names the grant the
            # attempt started with — not whatever a peer wrote while it dialled.
            self._block_on_auth(name, attempt.marker)
            self._abandon_reconnect(name, str(exc))
            return
        except Exception as exc:
            logger.warning("MCP reconnect attempt failed for %r: %s", name, exc)
            if not future.done():
                future.set_exception(exc)
                future.exception()  # mark retrieved; waiters still see the raise
            self._connect_futures.pop(name, None)
            if probe:
                self._probe_failed(name, epoch)
            else:
                self._schedule_reconnect(name)
            return
        if epoch != self._epoch or self._disposed:
            # A reload()/dispose() landed during the connect and its cancel
            # did not reach us: the round this attempt belonged to is gone, so
            # registering would resurrect a server its teardown already
            # handled (and, for a probe, close a breaker the new round owns).
            if conn.stack is not None:
                with suppress(Exception):
                    await conn.stack.aclose()
            return
        # Through the choke point: it closes the breaker when this was the
        # half-open probe, fires ``on_recovery`` and settles parked waiters.
        self._register_connection(conn)
        # Success resets the backoff LADDER only; the breaker window stays
        # intact so a flapping server still trips (MCP-07).
        self._backoff_index[name] = 0
        self._fire_tools_changed()

    async def _reconnect_for_call(self, name: str) -> ServerConnection | None:
        """Synchronous reconnect for the call-site retry (no backoff wait).

        Guarded like every other reconnect path (MCP-06): disposed/epoch
        mismatch and a tripped breaker short-circuit BEFORE reconnecting, and
        the attempt is recorded in the breaker window so a call-site retry on
        a dead server counts against the burst budget instead of resurrecting
        forever after ``disconnect_all``.
        """
        if self._disposed:
            return None
        cfg = self._configs.get(name)
        if cfg is None:
            return None
        if name in self._reconnect_suspended or name in self._auth_blocked:
            return None
        if not self._record_reconnect_attempt(name):
            logger.warning(
                "MCP reconnect breaker tripped for %r (call-site attempt); "
                "auto-reconnect paused, next attempt in %ds",
                name,
                int(self._next_probe_delay(name)),
            )
            # A trip like any other, so it gets the probe: this one leaves the
            # failing connection registered, and if its transport never closes
            # nothing else would ever arm one.
            self._schedule_probe(name)
            return None
        epoch = self._epoch
        await self._teardown_connection(name)
        attempt = _AttemptRecord()
        try:
            conn = await self._observed_connect(name, cfg, attempt=attempt)
        except (McpAuthRequiredError, McpAuthChallengeError) as exc:
            logger.info("MCP call-site reconnect needs authorization for %r", name)
            self._fire_auth_required(name, exc)
            # This arm previously recorded NOTHING, so the next tool call tried
            # the same dead grant again. Blocking here both stops that and makes
            # the server eligible for revalidation when the grant is replaced.
            self._block_on_auth(name, attempt.marker)
            return None
        except Exception as exc:
            logger.warning("MCP call-site reconnect failed for %r: %s", name, exc)
            return None
        if epoch != self._epoch or self._disposed:
            # disconnect_all ran while we were connecting: never resurrect.
            if conn.stack is not None:
                with suppress(Exception):
                    await conn.stack.aclose()
            return None
        self._register_connection(conn)
        self._backoff_index[name] = 0
        return conn

    async def _teardown_connection(self, name: str) -> None:
        """Close one connection's stack without touching registries.

        BOUNDED (:data:`CONNECTION_TEARDOWN_TIMEOUT_S`): a remote transport's
        close sends a session-terminate request over the network, and a dead
        network or wedged server must not hold session dispose — the path the
        user experiences as "quit hangs" — for the HTTP client's own 30 s
        connect timeout. On timeout the close is CANCELLED: the stdio
        transport responds by killing its child (see ``_stop``), and a
        cancelled remote close simply drops the connection on the floor,
        which is what a dead network leaves anyway.

        ``asyncio.timeout`` (never ``asyncio.wait_for``) bounds the close in THIS
        task without spawning a child task to exit anyio scopes, and unlike an
        anyio timeout scope it pushes no ``CancelScope`` above the stack's own
        scopes (which would make every stack exit out-of-order).
        """
        conn = self._connections.pop(name, None)
        if conn is None:
            return
        conn.closed_event.set()
        if conn.stack is not None:
            task = asyncio.current_task()
            cancelling_before = task.cancelling() if task is not None else 0
            try:
                async with asyncio.timeout(CONNECTION_TEARDOWN_TIMEOUT_S):
                    await conn.stack.aclose()
            except TimeoutError:
                logger.debug("MCP stack close timed out for %r", name)
            except BaseException as exc:  # noqa: BLE001 — classified below
                # Invariant: only an EXTERNAL cancellation of this task may
                # interrupt teardown. ``asyncio.timeout`` uncancels its own
                # timeout cancel on exit, and inner anyio scopes uncancel their
                # own scope cancels before exiting (forwarding them to a parent
                # scope only when that outer scope was cancelled too). So
                # ``cancelling()`` above ``cancelling_before`` means a cancel
                # from outside this close is still pending and must propagate.
                # Everything else — bare ``CancelledError`` raised by transport
                # close, scope-unwind errors, ``BaseExceptionGroup`` mixes — is
                # a property of closing this one stack and must never abort
                # ``disconnect_all``'s remaining cleanup or a caller's result.
                if task is not None and task.cancelling() > cancelling_before:
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    raise asyncio.CancelledError() from exc
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                logger.debug("MCP stack close failed for %r", name, exc_info=True)

    # --- notifications -------------------------------------------------------

    def _fire_tools_changed(self) -> None:
        """Invoke on_tools_changed with the full sorted tool list."""
        callback = self._on_tools_changed
        if callback is None:
            return
        tools = self.get_tools()
        try:
            outcome = callback(tools)
            if asyncio.iscoroutine(outcome):
                asyncio.get_running_loop().create_task(outcome)
        except Exception:
            logger.exception("on_tools_changed callback raised")


# Re-export for callers that serialize cache entries.
__all__ = [
    "AUTH_REVALIDATE_INTERVAL_S",
    "CHILD_QUIET_ENV",
    "RECONNECT_BACKOFF_S",
    "RECONNECT_BURST_LIMIT",
    "RECONNECT_BURST_WINDOW_S",
    "RECONNECT_PROBE_COOLDOWN_MAX_S",
    "RECONNECT_PROBE_COOLDOWN_S",
    "STARTUP_GATE_MS",
    "STDERR_TAIL_LINES",
    "McpConnectionError",
    "McpLoadResult",
    "McpManager",
    "McpServerStderr",
    "ServerConnection",
    "build_cmd_exe_argv",
    "build_stdio_argv",
    "escape_cmd_batch_arg",
    "escape_cmd_quoted_interior",
    "resolve_mcp_timeout_s",
    "stdio_start_new_session",
    "win32_process_target",
]
