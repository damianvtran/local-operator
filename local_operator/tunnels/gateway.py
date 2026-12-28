"""Authenticated, streaming loopback adapter for personal harnesses.

The Radient Worker rejects anonymous traffic at the edge; this gateway verifies
its short-lived, request-bound assertion before reaching a harness.
Loopback or a header's presence is never evidence of cloud authentication.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import httpx
import jwt
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import (
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from local_operator.mobile.auth import (
    COOKIE_NAME,
    IMAGE_SCOPE_HEADER,
    sign_cookie,
    sign_image_scope,
)
from local_operator.tunnels.config import validate_connection
from local_operator.tunnels.request_log import RequestLog, note_reason

MAX_BODY_BYTES = 10 * 1024 * 1024
# Cloud workspace uploads carry base64 JSON up to 25 MiB decoded (~33.4 MiB wire).
MAX_CLOUD_UPLOAD_BODY_BYTES = 36 * 1024 * 1024
MAX_STREAM_SECONDS = 60
AUTHORIZATION_LEASE_SECONDS = 30
#: Clock-skew leeway (seconds) for the Radient-signed origin assertion
#: (`OriginVerifier`). The edge mints `iat` on its own clock, so a host whose
#: clock trails the signer by a fraction of a second (a Windows host 0.77 s
#: behind was observed) would otherwise see `iat` in the future and fail every
#: request with ImmatureSignatureError. Five seconds absorbs that skew; the
#: assertion's own 30 s lifetime (exp - iat <= 30) is still enforced below.
#: Because PyJWT applies the leeway to `exp` too, a token is also accepted up
#: to this long after expiry; the nonce cache accounts for that window.
ORIGIN_ASSERTION_LEEWAY_SECONDS = 5
#: How long the gateway keeps serving on its LAST POSITIVE authorization while
#: the control plane gives no definitive answer (a 429, a 5xx, a timeout, no
#: network): measured from that positive check, never from the failure, so a
#: run of failures cannot keep extending it.
#:
#: Why 600 s: the edge WAF that rate-limited this computer on 2026-11-17
#: (`rate-backend-edge`, 2000 requests / 5 min per source IP) asks for "retry in
#: 300 seconds", and that day's 429s ran 08:57:35-08:59:38 in runtime.log (one
#: incident, ~2 min). Two WAF windows cover a full block plus the check that
#: observes its end; the 30 s lease alone closed the relay ~30 s into it.
#:
#: Why it is safe: the lease is a SECOND fence. Every relayed request must still
#: carry a fresh Radient-signed origin assertion (`OriginVerifier`: pinned RS256
#: keys, exp - iat <= 30 s, single-use jti), so a tunnel Radient revoked is not
#: reachable just because this computer cannot hear the revocation. And the
#: grace is never granted for a definitive answer: a 401/403/402/404, an
#: inactive record or a version change still close the relay at once
#: (`note_authorization_failure`, and the poller's restart branch), and the
#: grace is not re-earned after one until the next positive check: a transient
#: failure that follows a refusal leaves the relay shut.
AUTHORIZATION_GRACE_SECONDS = 600


logger = logging.getLogger(__name__)
#: One message per failure CLASS, never per surface: the logger name already
#: says which surface failed (gateway relay vs phone daemon), so both modules
#: spell this one event the same way.
STREAM_CLEANUP_FAILED = "stream cleanup failed"


class RelayStreamResponse(StreamingResponse):
    """Finalize the proxied origin even when ASGI cancels this response task.

    Two losses have to be covered separately, which is why the origin's own
    close arrives as ``on_close`` rather than being reached through the body
    generator alone. Starlette's task-group cancellation does not reliably
    finalize an async-for body blocked between sends; and a cancellation that
    lands before the generator's first ``__anext__`` leaves ``aclose()`` on that
    generator a no-op, so its ``finally`` never runs. A parked
    ``http.response.start`` is exactly that second case. Repeating the close is
    safe: ``httpx.Response.aclose`` is guarded by ``is_closed``.
    """

    def __init__(
        self,
        *args: Any,
        on_close: Callable[[], Awaitable[None]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._on_close = on_close

    async def stream_response(self, send) -> None:
        try:
            await super().stream_response(send)
        finally:
            await self._release_origin()

    async def _release_origin(self) -> None:
        for close in (getattr(self.body_iterator, "aclose", None), self._on_close):
            await _close_stream(close)


async def _close_stream(close: Callable[[], Awaitable[None]] | None) -> None:
    """Close one stream, reporting a failure instead of raising it.

    Both of this module's closers run while an exception is already in flight:
    the response's ``finally`` during a cancellation parked on ``send``, and the
    body generator's own ``finally`` when a plain client disconnect cancels the
    read loop mid-await. The second shape is why this is shared — an exception
    escaping the generator's cleanup replaces the request's CancelledError and
    reaches the operator as uvicorn's "Exception in ASGI application" for what
    is only a failed close. ``CancelledError`` is a BaseException and so still
    propagates untouched.
    """
    if close is None:
        return
    try:
        await close()
    except Exception:
        logger.warning(STREAM_CLEANUP_FAILED, exc_info=True)


PROOF_HEADER = "x-radient-tunnel-assertion"
# Why the gateway refused a relayed request, and what each surface says about it.
#
# The poller is the only component that sees the control plane's answer, so it
# records the reason on the gateway and both the phone's 503 and `lop tunnel
# status` read it back: one flat message for every cause is what made a computer
# that had merely lost its network read exactly like a revoked tunnel or a lapsed
# plan, and sent the operator to re-enroll a tunnel that was healthy.
#
# The copy is split by surface because the two can act differently — a phone
# browser has no command surface of its own, while a terminal is where this
# package's commands exist — and it lives here, with the vocabulary, so one cause
# cannot drift into two differently-worded sentences. Every string is a module
# literal: a detail reaches a phone render and an operator's support thread, so
# it must never carry an upstream body, a request URL, or a credential.
CONSOLE_URL = "https://console.radienthq.com/dashboard/tunnels"
#: The window the deferral's copy quotes, in seconds, and the ONE place this module
#: states it.
#:
#: A literal here on purpose, and the reason is the module boundary: `gateway`
#: deliberately imports neither `providers.auth_store` (which owns
#: `UNCONFIRMED_SEND_TTL_S`, derived there as one exchange window plus one
#: per-operation margin) nor `tunnels.report`, because it is the one tunnel module
#: the desktop server must not pull on boot — `tests/unit/test_import_graph.py`
#: pins that — and none of this module's readers needs a credential store to read a
#: sentence. So the number is declared here, used by BOTH deferral sentences and by
#: the `Retry-After` header so the header and the copy cannot disagree, and
#: `tests/unit/test_tunnels.py` holds it EQUAL to the store's derived bound — drift
#: fails a test instead of reaching a phone's screen (design round 1, D5; QA round
#: 1, Q1).
DEFERRAL_WINDOW_S = 120
UNREACHABLE = "control_plane_unreachable"
REFUSED = "authorization_refused"
#: The credential store DEFERRED the refresh: the refresh token's last exchange is
#: not settled, so presenting it again could revoke the whole token family. Not a
#: refusal and not a dead login — the store is waiting, the connector keeps
#: retrying, and the state clears itself within about two minutes — so it gets
#: copy of its own rather than the `REFUSED` sentence, which blamed the login for
#: a state the login had nothing to do with (that sentence is what a phone
#: rendered as "the authentication expired" through the whole outage).
AUTHORIZATION_DEFERRED = "authorization_deferred"
#: Two causes that USED to read as `UNREACHABLE` and are not (2026-11-11: a
#: loaded machine showed "control plane unreachable" while the API served every
#: request, which points an operator at their network or at Radient for a fault
#: in neither). `CONTROL_PLANE_TIMEOUT`: the request to Radient started but no
#: answer arrived in time — httpx's timeouts are `TransportError`s, so they fell
#: into the transport arm; slow is not the same claim as unreachable, and on a
#: busy machine the slowness is often local. `CREDENTIAL_STORE_BUSY`: this
#: computer's own credential store was held by another `lop` process past its
#: lock deadline, so no request was sent at all. Both clear by themselves.
CONTROL_PLANE_TIMEOUT = "control_plane_timeout"
CREDENTIAL_STORE_BUSY = "credential_store_busy"
#: Radient ANSWERED, with a 5xx: the control plane is up enough to reply and
#: failing on its side. It used to fall through to `REFUSED` (a field report on
#: 0.96.5: a 503 from `/v1/tunnels` read as "authorization refused", which sends
#: the operator to sign in again for a fault that is neither their login nor
#: their network). Transient: the connector keeps its existing retry cadence (the
#: poller's next pass, and the supervisor's documented 10 s restart floor on a
#: cold start), so no new timing is introduced for it.
SERVER_UNAVAILABLE = "server_unavailable"
#: Radient ANSWERED, and asked this computer to slow down (429) or timed the
#: request out (408). Neither says anything about the login or the plan: on
#: 2026-11-17 the edge WAF's per-IP rate limit answered the connector's poll with
#: 429, it fell through to `REFUSED`, and the phone told the operator their login
#: may have expired or their billing may be inactive while both were fine.
AUTHORIZATION_UNAVAILABLE = "authorization_unavailable"
NOT_AUTHORIZED = "tunnel_not_authorized"
LEASE_PENDING = "authorization_lease_pending"
# The connector's own terminal states, not relay refusals: the connector exited
# (successfully, so its supervisor does not retry it) because something needs a
# person. They travel in this vocabulary anyway, so the sentence an operator
# reads in `lop tunnel status`, the one a parked connector writes to
# `state.json`, and the 503 a phone would see if a live gateway ever reported
# one cannot drift into several wordings of one cause.
#
# `LOGIN_REQUIRED` is the one the incident needed. The other two only ever park:
# a live gateway never refuses relayed traffic for them, which is why they have
# no `RELAY_DETAIL` entry — inventing phone copy for a state no phone can reach
# would be copy that nothing can ever display.
LOGIN_REQUIRED = "login_required"
LOCAL_PREREQUISITE = "local_prerequisite"
REENROLMENT_REQUIRED = "reenrolment_required"
CLIENT_UPGRADE_REQUIRED = "client_upgrade_required"
#: The tunnel's OWNING login is gone from this device: `tunnel/config.json` names
#: a credential row that is no longer in the store (or one that is not a Radient
#: oauth row at all). NOT `LOGIN_REQUIRED`, and the difference is the whole point:
#: `LOGIN_REQUIRED` is a grant the identity provider refused, which signing in
#: again clears — while signing in HERE produces a NEW row and nothing re-points
#: the configuration at it, so `lop login radient` can never clear this state.
#: Its producer today is the login verdict (`report.login_verdict`), and it is
#: declared here, beside the reason codes, so its remedy below is keyed by the
#: same word the verdict reports and the two cannot drift (issue #1711).
OWNER_MISSING = "owner_missing"
#: The pinned login is DEAD (or gone) but a newer sign-in to the SAME Radient
#: account is already on this device (`api.same_account_successor` proves it).
#: Not a state the verdict reports — the verdict stays `login_required` /
#: `owner_missing`, which is still the truth about the pinned row — but a REMEDY
#: key: the sign-in that `LOGIN_REQUIRED` offers has already happened, and a
#: second one writes the same new row again, so the fix is the re-point. A
#: verified sign-in performs that re-point itself (`install.heal_pin_after_login`);
#: this remedy is for when it could not (a stopped tunnel brought back, a build
#: that predates the heal wrote the login).
LOGIN_SUPERSEDED = "login_superseded"
#: Radient ANSWERED and declined to serve this tunnel: `/connect` returns 403 for
#: any tunnel whose status is not `active` (and 402 is reserved for billing), and
#: the cold start finds the same thing in an inactive `/connect` record. These
#: used to fall through to `REFUSED`, whose remedy is a sign-in — a field report
#: (2026-11) had a freshly signed-in teammate's phone say the tunnel "isn't
#: active" while every surface told him to sign in again, which can never clear a
#: billing or console state. The connector refines the cloud's answer by reading
#: `/billing` (and the tunnel record) the way `setup.observe` does, so the code
#: names the ACTUAL blocker and each one maps to a fix a person can take:
#:
#: - `TUNNEL_INACTIVE`  suspended (or unrefined 403) with billing in order →
#:   reconnect, no spend.
#: - `TUNNEL_DISABLED`  switched off in the Radient console → the console.
#: - `BILLING_INACTIVE` billing was never activated (or HTTP 402) → accept the
#:   quote in setup.
#: - `BILLING_LAPSED`   billing was activated but is no longer eligible (credit
#:   ran out) → add credit.
#:
#: All four stay TRANSIENT on the supervisor's existing 10 s floor: each clears
#: from outside this process (a top-up, a console toggle), and the connector must
#: pick that up by itself rather than wait parked for a local command.
TUNNEL_INACTIVE = "tunnel_inactive"
TUNNEL_DISABLED = "tunnel_disabled"
BILLING_INACTIVE = "billing_inactive"
BILLING_LAPSED = "billing_lapsed"
#: The reasons whose copy lives in the `tunnel.status` catalogue rather than the
#: legacy English tables below (see `_localized`). Public because the TUI card
#: (`report.retrying_notice`) raises on exactly these transient causes: each
#: needs a person (or at least an explanation) yet never parks.
INACTIVE_REASONS = (TUNNEL_INACTIVE, TUNNEL_DISABLED, BILLING_INACTIVE, BILLING_LAPSED)
#: The causes that are NOT an answer about this tunnel: Radient could not be
#: reached, did not answer in time, failed on its side, asked this computer to
#: slow down, or this computer's own store was busy. The gateway keeps serving
#: on its last positive check through these (`AUTHORIZATION_GRACE_SECONDS`) and
#: the poller backs off on them. `AUTHORIZATION_DEFERRED` is deliberately absent:
#: it is a verdict about the LOGIN (its refresh is unsettled), and the login is
#: exactly what the lease exists to re-confirm.
TRANSIENT_REASONS = frozenset(
    {
        UNREACHABLE,
        CONTROL_PLANE_TIMEOUT,
        CREDENTIAL_STORE_BUSY,
        SERVER_UNAVAILABLE,
        AUTHORIZATION_UNAVAILABLE,
    }
)
_INACTIVE_REASONS = INACTIVE_REASONS

# What a phone is shown: self-contained, and carrying any link it needs, because
# there is nothing to type on that surface.
RELAY_DETAIL = {
    UNREACHABLE: (
        "This computer could not reach Radient to renew the relay authorization (its "
        "network may be down, or Radient may be unreachable). It reauthorizes by itself "
        "once the control plane answers again — check this computer's network "
        "connection if it does not clear."
    ),
    CONTROL_PLANE_TIMEOUT: (
        "This computer's request to Radient to renew the relay authorization timed "
        "out (that computer may be heavily loaded, or its connection slow). It "
        "reauthorizes by itself once a request completes."
    ),
    CREDENTIAL_STORE_BUSY: (
        "The computer running this tunnel could not open its own credential store in "
        "time because another Local Operator process was using it. It reauthorizes by "
        "itself once the store is free."
    ),
    REFUSED: (
        "Radient refused this computer's relay authorization check. The Radient login "
        "may have expired, or this tunnel's billing may be inactive. Sign in again on "
        f"that computer, and check billing at {CONSOLE_URL}."
    ),
    # What the phone is shown, and the two things the first draft left out (design
    # round 1, D1/D3; UX round 1, U1): the READER'S OWN ACTION — this body IS the
    # page, nothing refreshes it, and a reader who waits the window out and reloads
    # nothing sees byte-identical text — and the ESCALATION, because a stalling
    # endpoint re-arms a fresh window (see DEFERRAL_WINDOW_S) and a deferral that
    # keeps returning is exactly where a sign-in becomes the remedy. What it still
    # may not claim: that the login expired, that a sign-in is needed for THIS state,
    # or that the page updates on its own.
    AUTHORIZATION_DEFERRED: (
        "Remote access is paused: the computer running this tunnel is waiting for "
        "Radient to confirm a sign-in refresh. It clears by itself within about two "
        "minutes; reload this page to check. If it is still paused after that, sign "
        "in again on that computer."
    ),
    # The console is the remedy on both surfaces, so this one sentence serves both.
    NOT_AUTHORIZED: (
        "Radient is not authorizing this tunnel: it was revoked, suspended, disabled, "
        f"stopped on this computer, or changed in the console. Review it at {CONSOLE_URL}."
    ),
    LEASE_PENDING: (
        "The relay has not renewed its authorization yet. This normally clears by "
        "itself within a few seconds."
    ),
    LOGIN_REQUIRED: (
        "This computer's Radient login is no longer valid, so remote access is off "
        "until it is signed in again on this computer (check this tunnel's billing at "
        f"{CONSOLE_URL})."
    ),
}

# What `lop tunnel status` prints for the same cause. The two entries a PARKED
# connector's sentence travels in name no command, and by the same rule the shared
# copy is never allowed one: the park's `detail` is written into `state.json`, is
# forwarded to the desktop as `connector.detail`, and is rendered by the TUI card —
# so a command baked in here is a command some of those readers cannot run. Each
# surface appends its own spelling of `TERMINAL_REMEDY` instead. (`REFUSED` carried
# the same `/login radient` prose, so it took the same pass.) The lease-pending
# entry is the deliberate exception, and it is not the same thing: its sentence is
# advice for the terminal that is printing it — retry in a moment — and both
# commands in it are shell commands, which is also why the entry repeats the
# command that is printing the line, the circularity this split exists to avoid.
TERMINAL_DETAIL = {
    UNREACHABLE: (
        "This computer could not reach Radient to renew the relay authorization (its "
        "network may be down, or Radient may be unreachable). It retries every 10 "
        "seconds and reauthorizes by itself once the control plane answers; no local "
        "command is needed."
    ),
    REFUSED: (
        "Radient refused the connector's authorization check, so the relay stopped "
        "serving. Signing in again, or checking this tunnel's billing, is what clears "
        f"it: {CONSOLE_URL}."
    ),
    # COMMAND-FREE for the rule above, and because this sentence travels further than
    # this module's own surface: it is written into the park file, forwarded to the
    # desktop as `connector.detail` and rendered by the TUI card — the desktop
    # callout has no `Login:` line, so the window has to be HERE (design round 1,
    # D4). The first draft spent 15 words on the token-family mechanism, which is why
    # the store waits rather than what happened to the reader — that rationale lives
    # in the comment above the reason code — and its "no local command is needed"
    # absolute is gone for the same reason the phone's is (UX round 1, U1): the
    # window re-arms, so the remedy belongs on the persisting case.
    AUTHORIZATION_DEFERRED: (
        "Radient has not confirmed this computer's last sign-in refresh, so the "
        "connector is waiting for it to settle rather than sending that request "
        "again. It retries every 10 seconds and clears by itself within about two "
        "minutes; sign in again only if it persists past that."
    ),
    CONTROL_PLANE_TIMEOUT: (
        "A request to Radient to renew the relay authorization timed out before it "
        "was answered (this computer may be heavily loaded, or its connection slow). "
        "It retries every 10 seconds and reauthorizes by itself once a request "
        "completes; no local command is needed."
    ),
    CREDENTIAL_STORE_BUSY: (
        "The local credential store was busy: another Local Operator process held it "
        "past its lock deadline, so the connector could not read its sign-in and sent "
        "nothing to Radient. It retries every 10 seconds and clears by itself once "
        "the store is free; no local command is needed."
    ),
    LEASE_PENDING: (
        "The relay has not renewed its authorization yet. It retries every 10 seconds "
        "and usually clears a few seconds after the connector starts. Run lop tunnel "
        "status again shortly; if it persists, run lop tunnel install."
    ),
    # COMMAND-FREE, and that is the point of this entry rather than a style
    # choice: the sentence travels further than this surface. It is written into
    # the park file, printed verbatim by `lop tunnel status`, and forwarded to
    # the desktop as `connector.detail` (DESKTOP_API.md), so a command baked in
    # here is a command every one of those surfaces has to be able to run. The
    # one it used to carry (`/login radient`) is a TUI slash command, which a
    # shell answers with `no such file or directory` and a desktop callout can
    # only render as text. Each surface appends `TERMINAL_REMEDY` in its own
    # spelling instead (the CLI's `Login:` line and the TUI card do exactly
    # that), and `test_tunnels.py` holds this sentence to naming no command at
    # all.
    #
    # No console URL either: the terminal prints the billing block on the line
    # that is about billing when there is anything to bill, and a dead grant is
    # not a billing event. The PHONE copy above keeps its link because a phone
    # has no billing block to read it from.
    #
    # LENGTH: 134 cells, two rendered rows at 80 columns as the indented
    # continuation `lop tunnel status` prints (136 cells with that two-cell
    # indent, which is how QA round 1's Q1 counted it). It carries, for readers
    # that have no other line: the CAUSE (a Radient login that is no longer
    # valid), the CONSEQUENCE that makes this a park rather than a retry (it
    # stopped instead of retrying — the incident's own shape, and the one clause
    # a reader cannot recover from any other surface once the connector has
    # exited), and the REMEDY's shape, which is CONDITIONAL and has to be: a
    # sign-in to the SAME account re-points the tunnel at the new credential row
    # and restarts it (`install.heal_pin_after_login`), so it needs no command —
    # while a sign-in to a DIFFERENT account must never move that pin, and saying
    # so here is what stops the sentence promising what the identity check
    # refuses to do. The 2026-11-06 incident is the reason that distinction is in
    # the copy at all: the previous clause promised "signing in again starts it
    # again on its own" unconditionally, nothing re-bound the pin, and the
    # promise was false in the one case an operator was reading it from. It is
    # also the copy `state.json` persists and `DESKTOP_API.md` forwards as
    # `connector.detail`, so a shorter sentence here is a shorter sentence
    # everywhere. What D2 fixed was the WELDING — this sentence is its own
    # indented continuation row under a ONE-ROW state line, wrapping in the
    # terminal the way prose does, rather than being the third clause of a
    # 317-cell paragraph that buried the command. A future trim should weigh
    # those three clauses against each other rather than against the row count,
    # and the remedy clause may not go back to being unconditional.
    LOGIN_REQUIRED: (
        "The connector's Radient login is no longer valid, so it stopped instead of "
        "retrying. Only signing in to that same account restarts it."
    ),
}

#: The ONE command that clears each cause, as a value: the surface-specific half
#: of the copy, kept beside the sentences so the two cannot disagree. The
#: sentence above describes the condition; this table names the fix, and each
#: surface renders it in its own spelling — the CLI prints it verbatim
#: (`Login: sign-in expired — run lop login radient`), the TUI maps it to the
#: command a composer can run (`/login radient`), the park file persists it for
#: every reader, and the desktop route forwards it as `remedy.command`. The rule
#: this table exists to enforce is therefore the reverse of what a sentence
#: carrying its own command enforced: nothing is duplicated, so nothing can
#: drift.
#: `UNREACHABLE` and `LEASE_PENDING` name the CHECK rather than a fix, because
#: their copy says the connector clears those by itself: handing the operator a
#: repair command there would send them to fix something that is not broken.
TERMINAL_REMEDY = {
    UNREACHABLE: "lop tunnel status",
    # Self-clearing like `UNREACHABLE`, so they name the check, not a repair.
    CONTROL_PLANE_TIMEOUT: "lop tunnel status",
    CREDENTIAL_STORE_BUSY: "lop tunnel status",
    SERVER_UNAVAILABLE: "lop tunnel status",
    AUTHORIZATION_UNAVAILABLE: "lop tunnel status",
    REFUSED: "lop login radient",
    NOT_AUTHORIZED: "lop tunnel connect",
    LEASE_PENDING: "lop tunnel status",
    LOGIN_REQUIRED: "lop login radient",
    # The command that RE-POINTS, not a sign-in: the login this tunnel was
    # enrolled with is no longer on this device, so a fresh sign-in alone cannot
    # clear the state (it is a new row under the same, stale configuration).
    # `lop tunnel configure` does — bare, it falls back from the dead pinned id
    # to the current login (see `tunnels/cli.py`), and it says which account owns
    # the tunnel when the current login is not that account.
    OWNER_MISSING: "lop tunnel configure",
    # The same re-point, for a dead pin whose account already signed in again:
    # bare `lop tunnel configure` falls back from it to that same-account row
    # (`api.usable_credential_id`). Its own key rather than a reuse of
    # `OWNER_MISSING`'s, so the two causes can diverge without a hunt.
    LOGIN_SUPERSEDED: "lop tunnel configure",
    # Names the CHECK rather than a fix, by the rule above: this state clears itself,
    # and handing the operator `lop login radient` for it would be the misdirection
    # this code exists to remove.
    AUTHORIZATION_DEFERRED: "lop tunnel status",
    # The two local-repair codes: their sentences are the failure's own fixed
    # literal rather than an entry above (each one names its own missing
    # prerequisite, which no single sentence could), so this table is where the
    # COMMAND the operator has to run is pinned in one place.
    LOCAL_PREREQUISITE: "lop tunnel install",
    REENROLMENT_REQUIRED: "lop tunnel connect",
    CLIENT_UPGRADE_REQUIRED: "lop update",
    # The guided setup reads fresh billing and names the one step that clears
    # each of these (reconnect, accept the quote, add credit, or the console);
    # never `lop login radient`, which is the misdirection these codes remove.
    TUNNEL_INACTIVE: "lop tunnel setup",
    TUNNEL_DISABLED: "lop tunnel setup",
    BILLING_INACTIVE: "lop tunnel setup",
    BILLING_LAPSED: "lop tunnel setup",
}

#: The ACTION a graphical surface offers for each reason: the `remedy.kind`
#: vocabulary the desktop setup route already speaks (`sign_in`, `run`,
#: `accept_quote`, `add_credit`, `restore_owner`, `check_status`, ...), extended
#: with three kinds for states a button cannot fix:
#:
#: - `open_console` — the fix is a toggle in the Radient console (a link, no run).
#: - `wait_network` — this computer could not reach Radient; it reconnects by
#:   itself (no button). Relay backoff and the supervisor already recover from a
#:   network change; what was missing was saying so.
#: - `wait_radient` — Radient answered with its own error; nothing local to do.
#:
#: One table beside the reason codes, read by the gateway's 503 body (so a phone
#: can render the action), `report.remedy` (`GET /v1/desktop/tunnel`) and the
#: setup route, so a cause cannot map to two different buttons. A terminal surface
#: keeps `TERMINAL_REMEDY`; this is its button-shaped twin.
REMEDY_KIND = {
    UNREACHABLE: "wait_network",
    CONTROL_PLANE_TIMEOUT: "wait_network",
    CREDENTIAL_STORE_BUSY: "check_status",
    SERVER_UNAVAILABLE: "wait_radient",
    AUTHORIZATION_UNAVAILABLE: "wait_radient",
    AUTHORIZATION_DEFERRED: "wait_radient",
    LEASE_PENDING: "check_status",
    REFUSED: "sign_in",
    NOT_AUTHORIZED: "open_console",
    LOGIN_REQUIRED: "sign_in",
    OWNER_MISSING: "restore_owner",
    # The re-point and the local repairs are what the setup run performs, so
    # they share its one primary action.
    LOGIN_SUPERSEDED: "run",
    LOCAL_PREREQUISITE: "run",
    REENROLMENT_REQUIRED: "run",
    CLIENT_UPGRADE_REQUIRED: "update_client",
    TUNNEL_INACTIVE: "run",
    TUNNEL_DISABLED: "open_console",
    BILLING_INACTIVE: "accept_quote",
    BILLING_LAPSED: "add_credit",
}

#: Kinds that render NO button: the state clears without anyone acting, and a
#: control would invite a person to "fix" something that is not broken.
WAITING_KINDS = frozenset({"wait_network", "wait_radient", "wait_reconnect"})

#: Kinds whose whole fix is in the Radient console (a link): they carry NO setup
#: command, because setup can neither add credit nor override an owner's console
#: switch-off, and `lop tunnel setup` there only pointed back at the console
#: (#3945 round 1, Q8).
CONSOLE_KINDS = frozenset({"add_credit", "open_console"})


def remedy_kind(reason: str) -> str | None:
    """The `remedy.kind` for a reason code, or ``None`` for one this build lacks.

    ``None`` rather than a guess: a daemon from another version naming a state
    this build does not know must not be handed a button that may do nothing.
    """
    return REMEDY_KIND.get(reason)


#: Readable forms of the reason codes, for surfaces that show a short state on
#: one line (`Connector: parked — login required (since 14:32)`). The CODE is
#: what travels in `state.json` and in JSON output; this is only its label, and
#: it lives beside the vocabulary so a new code cannot ship without one.
REASON_LABEL = {
    UNREACHABLE: "control plane unreachable",
    CONTROL_PLANE_TIMEOUT: "request to Radient timed out",
    CREDENTIAL_STORE_BUSY: "local credential store busy",
    # English fallback only; the keyed `tunnel.status` copy wins (`_localized`).
    AUTHORIZATION_UNAVAILABLE: "Radient asked to slow down",
    REFUSED: "authorization refused",
    AUTHORIZATION_DEFERRED: "sign-in refresh deferred",
    NOT_AUTHORIZED: "not authorized",
    LEASE_PENDING: "waiting for authorization",
    LOGIN_REQUIRED: "login required",
    OWNER_MISSING: "tunnel login missing",
    LOGIN_SUPERSEDED: "newer sign-in not in use",
    LOCAL_PREREQUISITE: "prerequisite missing",
    REENROLMENT_REQUIRED: "needs re-enrolment",
    # English fallbacks only; the keyed `tunnel.status` copy wins (`_localized`).
    # Not "tunnel not active": that is the phrase the field report asked to
    # retire (#3945 round 1, D3/R5/Q7); it now matches the detail sentence.
    TUNNEL_INACTIVE: "paused by Radient — reconnecting",
    TUNNEL_DISABLED: "tunnel turned off in the console",
    BILLING_INACTIVE: "billing not activated",
    BILLING_LAPSED: "billing lapsed",
}


def reason_label(reason: str) -> str:
    """The short label for a reason code, or the code itself if unknown.

    A code this build does not know is shown verbatim rather than as "unknown":
    a daemon from another version naming its own state is more useful to an
    operator than a shrug, and `terminal_detail` already takes that position.
    """
    localized = _localized(reason)
    if localized is not None:
        return localized[0]
    return REASON_LABEL.get(reason, reason)


def terminal_detail(reason: str, relay_detail: str) -> str:
    """The sentence `lop tunnel status` prints for a refusal reason.

    Falls back to the relay's own detail for a reason this build does not know —
    a daemon from another version — rather than saying nothing about a cause the
    daemon plainly named.
    """
    localized = _localized(reason)
    if localized is not None:
        return localized[1]
    return TERMINAL_DETAIL.get(reason, relay_detail)


def relay_detail(reason: str) -> str:
    """The phone-facing sentence for a refusal reason (the 503 body's ``detail``)."""
    localized = _localized(reason)
    if localized is not None:
        return localized[2]
    return RELAY_DETAIL[reason]


def _localized(reason: str) -> tuple[str, str, str] | None:
    """``(label, terminal detail, relay detail)`` for a reason whose copy is keyed.

    The tables above predate the i18n catalogues and are still English
    literals; copy ADDED since then lives in the `tunnel.status` namespace
    (AGENTS.md: new user-facing copy is keyed), so it is resolved here, at call
    time — never at import, so a live language change is followed — and every
    caller keeps reading one vocabulary through `reason_label`,
    `terminal_detail` and `relay_detail`. Imported lazily to keep this module's
    import graph (pinned in `tests/unit/test_import_graph.py`) unchanged.
    """
    if reason == CLIENT_UPGRADE_REQUIRED:
        from local_operator.tunnels import upgrade

        return (upgrade.label(), upgrade.detail(), upgrade.plain())
    if (
        reason not in (SERVER_UNAVAILABLE, AUTHORIZATION_UNAVAILABLE)
        and reason not in _INACTIVE_REASONS
    ):
        return None
    from local_operator.i18n.keys import tunnel_status
    from local_operator.i18n.text import tr

    _t = tr("tunnel.status")
    if reason == AUTHORIZATION_UNAVAILABLE:
        # Its own namespace, not `tunnel.status`: adding keys there would change
        # the English bytes every locale's `tunnel.status` audit is pinned to and
        # un-ship all seven translations until each is re-audited.
        from local_operator.i18n.keys import tunnel_transient

        _tt = tr("tunnel.transient")
        return (
            _tt(tunnel_transient.authorization_unavailable_label()),
            _tt(tunnel_transient.authorization_unavailable_terminal()),
            _tt(tunnel_transient.authorization_unavailable_relay()),
        )
    if reason == SERVER_UNAVAILABLE:
        return (
            _t(tunnel_status.server_unavailable_label()),
            _t(tunnel_status.server_unavailable_terminal()),
            _t(tunnel_status.server_unavailable_relay()),
        )
    # The four inactive-tunnel causes carry ONE surface-neutral sentence each:
    # the remedy they name (reconnect, accept the price, add credit, the
    # console) is the same action wherever it is read, and none of them names a
    # command — the sentence reaches the phone, the desktop and the TUI card, and
    # a non-technical reader must never be sent to a terminal.
    label, detail = {
        TUNNEL_INACTIVE: (
            tunnel_status.tunnel_inactive_label(),
            tunnel_status.tunnel_inactive_detail(url=CONSOLE_URL),
        ),
        TUNNEL_DISABLED: (
            tunnel_status.tunnel_disabled_label(),
            tunnel_status.tunnel_disabled_detail(url=CONSOLE_URL),
        ),
        BILLING_INACTIVE: (
            tunnel_status.billing_inactive_label(),
            tunnel_status.billing_inactive_detail(),
        ),
        BILLING_LAPSED: (
            tunnel_status.billing_lapsed_label(),
            tunnel_status.billing_lapsed_detail(url=CONSOLE_URL),
        ),
    }[reason]
    return (_t(label), _t(detail), _t(detail))


# Only presentation/protocol headers cross the boundary. In particular the
# owner's Radient cookies and bearer must never reach a local harness,
# whose plugins/tools may log, reflect, or export request headers.
_REQUEST_HEADERS = {
    "accept",
    "accept-encoding",
    "accept-language",
    "content-type",
    "range",
    "if-none-match",
    "if-modified-since",
    "last-event-id",
    "origin",
}
# ADR 0006 §4 rule 2's per-device proof: ``X-Lop-Device`` names the phone's
# install id and ``X-Lop-Device-Key`` carries the key the relay minted for that
# device at registration. They are forwarded so the relay can attribute a
# request to ONE device (the cookie this gateway injects is the computer's,
# shared by every phone), which the credential report and the per-device
# custom-sound readiness both need. Safe to forward because the relay is the
# authority, not this hop: it compares the key in constant time against the one
# it stored (``push_devices.device_key_matches``), so a forged value moves
# nothing. Lowercase because the incoming ``Headers`` keys are (see
# ``test_the_gateway_allowlist_matches_lowercase_and_only_lowercase``).
# ONLY to the local-operator relay, never in ``_REQUEST_HEADERS``: the key is a
# local-operator credential and another harness has no use for it, and that
# allowlist's own rule is that a harness may log what it is handed.
_LOCAL_OPERATOR_DEVICE_HEADERS = ("x-lop-device", "x-lop-device-key")
# The relay's pairing filing route and the gateway-owned header that carries the
# edge assertion to it (``mobile.pair_requests.ASSERTION_HEADER`` names the same
# string; restated here so the gateway does not import the relay's filer).
_PAIR_FILING_PATH = "/api/pair/request"
_PAIR_ASSERTION_HEADER = "x-lop-radient-assertion"
_RESPONSE_HEADERS = {
    "content-type",
    "content-length",
    "content-encoding",
    "content-range",
    "accept-ranges",
    "etag",
    "last-modified",
    "vary",
    "x-accel-buffering",
}


class OriginVerifier:
    """Keys pinned by an authenticated /connect response, never by a request.

    Only RS256 public keys from the trusted control plane are admitted. A
    token-selected kid can select one of them, never trigger a URL retrieval.
    Rotating the origin key increments the tunnel version and reconnects.
    """

    def __init__(self, access: dict[str, Any], client: httpx.AsyncClient) -> None:
        self.access = access
        self.client = client
        self.keys: dict[str, Any] = {}
        for row in access["jwks"]["keys"]:
            # A repeated kid makes key selection ambiguous, and a dict
            # comprehension resolves that ambiguity silently by position: the
            # last row wins. A JWKS carrying both the real key and a second key
            # under the same kid would then be accepted, with which one
            # verifies tokens decided by serialization order rather than by
            # policy. Refuse the whole set instead of picking a winner.
            if row["kid"] in self.keys:
                raise ValueError("Duplicate key identifier in pinned origin keys.")
            self.keys[row["kid"]] = jwt.PyJWK.from_dict(row).key
        if any(key.key_size < 2048 for key in self.keys.values()):
            raise ValueError("Origin proof requires RSA keys of at least 2048 bits.")
        self.used: dict[str, float] = {}

    async def verify(
        self,
        token: str,
        *,
        host: str,
        harness_id: str,
        method: str,
        target: str,
        body: bytes,
        websocket: bool = False,
    ) -> dict[str, Any]:
        if not token or len(token) > 16384:
            raise ValueError("Missing origin assertion.")
        header = jwt.get_unverified_header(token)
        kid = header.get("kid")
        if header.get("alg") != "RS256" or not isinstance(kid, str):
            raise ValueError("Invalid origin assertion.")
        key = self.keys.get(kid)
        if key is None:
            raise ValueError("Origin signing key unavailable.")
        claims = jwt.decode(
            token,
            key,
            algorithms=["RS256"],
            audience=host,
            issuer=self.access["issuer"],
            leeway=ORIGIN_ASSERTION_LEEWAY_SECONDS,
            options={"require": ["exp", "iat", "iss", "aud", "sub", "jti"]},
        )
        expected = {
            "aud": host,
            "sub": self.access["owner_account_id"],
            "tunnel_id": self.access["tunnel_id"],
            "version": self.access["version"],
            "harness_id": harness_id,
            "method": method,
            "target": target,
            "body_sha256": hashlib.sha256(body).hexdigest(),
        }
        if any(claims.get(k) != value for k, value in expected.items()):
            raise ValueError("Origin assertion does not authorize this request.")
        if not isinstance(claims.get("version"), int) or isinstance(claims["version"], bool):
            raise ValueError("Invalid origin assertion version.")
        issued, expires = claims["iat"], claims["exp"]
        if (
            not isinstance(issued, int)
            or isinstance(issued, bool)
            or not isinstance(expires, int)
            or isinstance(expires, bool)
            or not 0 < expires - issued <= 30
        ):
            raise ValueError("Origin assertion lifetime exceeds thirty seconds.")
        # A replayed idempotent read yields the same bytes the captor already
        # holds, so GET/HEAD/OPTIONS are exempt to keep the nonce cache small.
        # A WebSocket upgrade is signed as method="GET" but is NOT idempotent:
        # replaying it opens an ADDITIONAL live bidirectional channel to the
        # harness, which the captor can then drive. It therefore consumes the
        # nonce like a mutation. The edge mints a fresh jti per request
        # (Worker setJti(crypto.randomUUID()) on the single forward path that
        # upgrades take), so legitimate rapid reconnects each carry their own
        # nonce and are unaffected.
        if websocket or method not in {"GET", "HEAD", "OPTIONS"}:
            # No await between check and insertion: concurrent replays on this
            # event loop cannot both pass. Refuse a full cache rather than
            # evict a still-live nonce and reopen its replay window.
            now = time.time()
            self.used = {key: expiry for key, expiry in self.used.items() if expiry > now}
            nonce = claims["jti"]
            if (
                not isinstance(nonce, str)
                or not nonce
                or nonce in self.used
                or len(self.used) >= 10000
            ):
                raise ValueError("Replayed origin assertion.")
            # PyJWT's leeway also accepts the token up to ORIGIN_ASSERTION_LEEWAY_SECONDS
            # after `exp`, so the nonce must stay remembered for the whole
            # acceptance window: pruning at `exp` alone would let a token still
            # admitted during the expiry leeway be replayed once its cache entry
            # is gone.
            self.used[nonce] = float(expires) + ORIGIN_ASSERTION_LEEWAY_SECONDS
        return claims


class Gateway:
    def __init__(
        self,
        connection: dict[str, Any],
        client: httpx.AsyncClient,
        *,
        mobile_password: str | None = None,
        opencode_basic: dict[str, str] | None = None,
        connector_ready: Callable[[], bool] | None = None,
        connector_transport: Callable[[], str] | None = None,
        cloudflared_running: Callable[[], bool] | None = None,
        max_stream_seconds: float | None = None,
    ) -> None:
        # Keyword-only per-stream lifetime cap. Resolve MAX_STREAM_SECONDS at
        # construction time rather than import time so tests/operators patching the
        # module default still take effect; default stays 60 s on device tunnels and
        # Radient Cloud runners pass 1800 s to outlive the 1200 s SSE window (§3.2).
        self.max_stream_seconds = float(
            MAX_STREAM_SECONDS if max_stream_seconds is None else max_stream_seconds
        )
        self.connection = validate_connection(connection)
        self.client = client
        self.verifier = OriginVerifier(connection["origin_auth"], client)
        self.mobile_password = mobile_password
        self.opencode_basic = opencode_basic
        self.connector_ready = connector_ready or (lambda: False)
        # Which connector carries public traffic (`relay` or `cloudflare`), and
        # whether cloudflared is still up beside the relay during the dual-run.
        # Reported on the loopback health answer only, so `lop tunnel status`
        # and the desktop setup route can say which path this device is on
        # without a second source of truth.
        self.connector_transport = connector_transport or (lambda: "cloudflare")
        self.cloudflared_running = cloudflared_running or self.connector_ready
        self.authorized_until = time.monotonic() + AUTHORIZATION_LEASE_SECONDS
        self.revoked = False
        # The last reason the poller could not renew the lease, as a `reason`
        # code. Every successful renewal clears it.
        self.authorization_failure: str | None = None
        # When the control plane last said YES (monotonic), or None before the
        # first positive check. The grace is measured from here and only from
        # here: the boot lease is not a positive answer, so a gateway whose very
        # first poll fails never borrows the grace.
        self.last_authorized_at: float | None = None
        # When the poller will ask again (monotonic), or None when it has not
        # said. Read by `refusal_headers` so `Retry-After` is the honest time to
        # the next check rather than a guess.
        self.next_check_at: float | None = None

    def authorize(self) -> None:
        now = time.monotonic()
        self.authorized_until = now + AUTHORIZATION_LEASE_SECONDS
        self.last_authorized_at = now
        self.authorization_failure = None
        self.next_check_at = None

    def grace_remaining(self) -> float:
        """Seconds of grace left from the last positive check (0 when none)."""
        if self.last_authorized_at is None:
            return 0.0
        return max(0.0, self.last_authorized_at + AUTHORIZATION_GRACE_SECONDS - time.monotonic())

    def note_authorization_failure(self, reason: str, *, retry_after: float | None = None) -> None:
        """Record why the poller could not renew the relay lease.

        Called only from the poller (`service.authorization_failure_reason`),
        which is the one place the control plane's failure is observable. The
        reason survives until a renewal succeeds, so the phone and
        `lop tunnel status` still name the cause after the fact.

        A TRANSIENT reason (no definitive answer: see `TRANSIENT_REASONS`) keeps
        the relay open until `AUTHORIZATION_GRACE_SECONDS` after the last
        positive check; every other reason pulls the lease back to its normal
        bound from that check, so a definitive refusal that follows a run of
        429s closes the relay at once instead of riding the grace out. A
        definitive reason also FORFEITS the grace: it clears
        ``last_authorized_at``, so a transient failure after it (a network blip,
        one more 429) finds no positive check to measure from and cannot reopen
        the relay; only the next successful `authorize()` earns the grace back.
        ``retry_after`` is when the poller will ask again, in seconds.
        """
        self.authorization_failure = reason
        now = time.monotonic()
        self.next_check_at = now + retry_after if retry_after is not None else None
        if self.last_authorized_at is None:
            return
        if reason in TRANSIENT_REASONS:
            self.authorized_until = max(
                self.authorized_until, self.last_authorized_at + AUTHORIZATION_GRACE_SECONDS
            )
        else:
            self.authorized_until = min(
                self.authorized_until, self.last_authorized_at + AUTHORIZATION_LEASE_SECONDS
            )
            # Without this, positive -> REFUSED -> UNREACHABLE re-opened the
            # relay for the rest of the 600 s (PR #4168 review R1): the
            # transient branch above measures from this timestamp.
            self.last_authorized_at = None

    def refusal_reason(self) -> str:
        """The reason this gateway is refusing relayed requests right now.

        A withdrawal outranks a recorded failure: both can be true at once, and
        the withdrawal is the one the operator has to act on.
        """
        if self.revoked:
            return NOT_AUTHORIZED
        return self.authorization_failure or LEASE_PENDING

    def refusal(self) -> dict[str, str]:
        """The `reason`/`detail` pair for the current refusal, without a status.

        Shared by the 503 body and the health payload so the phone and the
        terminal cannot disagree about the cause.
        """
        reason = self.refusal_reason()
        body = {"detail": relay_detail(reason), "reason": reason}
        # The action a phone can render beside the sentence (additive: older
        # phones key on `reason`/`detail` and ignore it). Omitted for a code
        # with no mapping rather than sent as null.
        kind = remedy_kind(reason)
        if kind is not None:
            body["kind"] = kind
        return body

    def unavailable_body(self) -> dict[str, str]:
        """The phone-facing 503 body.

        `detail` leads deliberately: a phone renders this body as JSON in its
        browser, where the human sentence is the part that names the cause and
        the remedy, and it must not sit behind a generic error string and a
        machine token. `error` keeps its long-standing value for anything that
        keys on it.
        """
        body = self.refusal()
        body["error"] = "tunnel authorization unavailable"
        return body

    def refusal_headers(self) -> dict[str, str]:
        """Headers for the refusal response, when a reason has one to add.

        Only the DEFERRAL does: it is the one refusal with a known bound, so
        `Retry-After` is what lets a client — a phone's fetch, a script, an
        operator with curl — wait the right amount instead of guessing, and it is
        the same number the sentence quotes (`DEFERRAL_WINDOW_S`), so the header
        and the copy cannot drift apart (QA round 1, Q1; UX round 1, U3). A
        withdrawal or an unknown cause gets no header: there is no honest number
        to give, and inventing one would be the same promise the copy refuses to
        make.
        """
        reason = self.refusal_reason()
        if reason == AUTHORIZATION_DEFERRED:
            return {"Retry-After": str(DEFERRAL_WINDOW_S)}
        # A transient refusal has an honest number too: when the poller asks
        # Radient again. A client that waits for it (the phone's reconnect loop)
        # neither hammers a gateway that cannot change its answer sooner nor
        # gives up on one that is about to recover.
        if reason in TRANSIENT_REASONS and self.next_check_at is not None:
            return {"Retry-After": str(max(1, math.ceil(self.next_check_at - time.monotonic())))}
        return {}

    @staticmethod
    def target(scope: Mapping[str, Any]) -> str:
        return (
            scope["raw_path"] + (b"?" + scope["query_string"] if scope["query_string"] else b"")
        ).decode("ascii")

    def harness(self, host: str) -> dict[str, Any] | None:
        return next(
            (
                h
                for h in self.connection["tunnel"]["harnesses"]
                if h["enabled"] and h["hostname"] == host
            ),
            None,
        )

    def headers(self, incoming: Any, host: str, harness: dict[str, Any]) -> dict[str, str]:
        headers = {k: v for k, v in incoming.items() if k in _REQUEST_HEADERS}
        # httpx.AsyncClient auto-injects `Accept-Encoding: gzip, deflate` when
        # the header is absent, while handle() streams `upstream.aiter_raw()`
        # and forwards `content-encoding` verbatim. Pin `identity` whenever the
        # client omitted Accept-Encoding so identity-only callers never receive
        # unsolicited gzipped bytes.
        if "accept-encoding" not in headers:
            headers["accept-encoding"] = "identity"
        headers["host"] = host
        # OpenCode 1.18.5 requires this explicit request marker to issue its
        # short-lived PTY WebSocket ticket. Preserve only its defined value for
        # that harness; never synthesize it or relax Origin/proof verification.
        if harness["id"] == "opencode" and incoming.get("x-opencode-ticket") == "1":
            headers["x-opencode-ticket"] = "1"
        if harness["id"] == "local-operator":
            if not self.mobile_password:
                raise ValueError("Mobile relay is not installed.")
            headers["cookie"] = f"{COOKIE_NAME}={sign_cookie(self.mobile_password)}"
            for name in _LOCAL_OPERATOR_DEVICE_HEADERS:
                value = incoming.get(name)
                if value:
                    headers[name] = value
        elif self.opencode_basic:
            credential = self.opencode_basic["username"] + ":" + self.opencode_basic["password"]
            headers["authorization"] = "Basic " + base64.b64encode(credential.encode()).decode()
        return headers

    async def handle(self, request: Request) -> Response:
        host = request.headers.get("host", "").lower()
        if (
            request.url.path == "/_lop_tunnel/health"
            and host == f"127.0.0.1:{self.connection['gateway_port']}"
        ):
            payload: dict[str, Any] = {
                "ok": not self.revoked and time.monotonic() < self.authorized_until,
                "connected": self.connector_ready(),
                "transport": self.connector_transport(),
                "cloudflared": self.cloudflared_running(),
            }
            if not payload["ok"]:
                # The same cause the phone is given, so `lop tunnel status` can
                # print why the relay is refusing instead of a bare state. No
                # `error` key: this response is a success, and `error` is this
                # gateway's failure-body field everywhere else.
                payload.update(self.refusal())
            return JSONResponse(payload)
        if self.revoked or time.monotonic() >= self.authorized_until:
            note_reason(request.scope, self.refusal_reason())
            return JSONResponse(
                self.unavailable_body(), status_code=503, headers=self.refusal_headers()
            )
        harness = self.harness(host)
        if harness is None:
            note_reason(request.scope, "unknown_host")
            return JSONResponse({"error": "unknown tunnel host"}, status_code=404)
        expected_origin = "https://" + host
        origin = request.headers.get("origin")
        # A signed document navigation is how a phone opens a saved/shared
        # harness URL. Fetch Metadata marks that cross-site even though the
        # edge already authenticated it. Only safe top-level navigation gets
        # this exception; sibling fetches and browser mutations remain denied.
        navigation = (
            request.method in {"GET", "HEAD"}
            and request.headers.get("sec-fetch-mode") == "navigate"
        )
        if (
            (origin is not None and origin != expected_origin)
            or (
                request.headers.get("sec-fetch-site") in {"cross-site", "same-site"}
                and not navigation
            )
            or (request.method not in {"GET", "HEAD", "OPTIONS"} and origin != expected_origin)
        ):
            note_reason(request.scope, "cross_origin")
            return JSONResponse({"error": "same-origin request required"}, status_code=403)
        body_limit = (
            MAX_CLOUD_UPLOAD_BODY_BYTES
            if request.method == "POST" and request.url.path == "/api/cloud-workspace/upload"
            else MAX_BODY_BYTES
        )
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > body_limit:
                note_reason(request.scope, "body_too_large")
                return JSONResponse({"error": "request body too large"}, status_code=413)
        if request.method in {"GET", "HEAD"} and body:
            note_reason(request.scope, "unexpected_body")
            return JSONResponse({"error": "GET/HEAD bodies are not supported"}, status_code=400)
        try:
            await self.verifier.verify(
                request.headers.get(PROOF_HEADER, ""),
                host=host,
                harness_id=harness["id"],
                method=request.method,
                target=self.target(request.scope),
                body=bytes(body),
            )
        except (ValueError, KeyError, TypeError, jwt.PyJWTError, httpx.HTTPError):
            note_reason(request.scope, "origin_proof_invalid")
            return JSONResponse(
                {"error": "valid Radient origin assertion required"}, status_code=401
            )
        # Uploads can yield to the policy poller for arbitrarily long periods.
        # Authorization at request arrival cannot authorize a later mutation:
        # recheck after consuming/verifying its body, immediately before any
        # harness request or local side effect begins.
        if self.revoked or time.monotonic() >= self.authorized_until:
            note_reason(request.scope, self.refusal_reason())
            return JSONResponse(
                self.unavailable_body(), status_code=503, headers=self.refusal_headers()
            )
        if request.url.path == "/logout":
            response = RedirectResponse("/_radient/logout", status_code=303)
            response.headers["Clear-Site-Data"] = '"storage"'
            return response
        if request.url.path == "/login" and harness["id"] == "local-operator":
            return RedirectResponse("/", status_code=303)
        # Preserve the checked public Host for the relay's independent Origin
        # check. The destination remains a literal loopback address regardless.
        try:
            headers = self.headers(request.headers, host, harness)
        except ValueError:
            note_reason(request.scope, "mobile_relay_not_installed")
            return JSONResponse({"error": "mobile relay is not installed"}, status_code=503)
        if (
            harness["id"] == "local-operator"
            and request.method == "POST"
            and re.fullmatch(r"/api/sessions/[^/]+/image-(chunk|command)", request.url.path)
            and self.mobile_password
        ):
            # The verifier just checked all three fields, the body and the target.
            # Never forward a caller's scope or the underlying account identity.
            access = self.connection["origin_auth"]
            headers[IMAGE_SCOPE_HEADER] = sign_image_scope(
                self.mobile_password,
                headers["cookie"].partition("=")[2],
                access["owner_account_id"],
                access["tunnel_id"],
                access["version"],
            )
        if (
            harness["id"] == "local-operator"
            and request.method == "POST"
            and request.url.path == _PAIR_FILING_PATH
        ):
            # PAIRING DESIGN v2 §1 item 1: the assertion this gateway JUST verified for
            # this exact request rides to the relay under a gateway-owned name, so the
            # relay can re-verify it and file the card as edge-attested (confirm mode).
            # Only this one path: no other route has a use for it, and the allowlist's
            # rule (a harness may log what it is handed) argues for the narrowest
            # forward. An inbound header of this name never crosses -- ``headers()``
            # copies an allowlist that does not contain it -- so the only value the
            # relay can see is the one set here.
            headers[_PAIR_ASSERTION_HEADER] = request.headers.get(PROOF_HEADER, "")
        target = httpx.URL(
            scheme="http",
            host="127.0.0.1",
            port=harness["port"],
            raw_path=request.scope["raw_path"]
            + (b"?" + request.scope["query_string"] if request.scope["query_string"] else b""),
        )
        try:
            upstream = await self.client.send(
                self.client.build_request(
                    request.method, target, headers=headers, content=bytes(body)
                ),
                stream=True,
                follow_redirects=False,
            )
        except httpx.HTTPError as failure:
            # The class name only (never its text: httpx echoes the URL). It is
            # the split the field report needed: a harness that refused the
            # connection is down, one that timed out is up and stuck.
            note_reason(request.scope, f"harness_{type(failure).__name__}")
            return JSONResponse({"error": "local harness unavailable"}, status_code=502)
        response_headers = {k: v for k, v in upstream.headers.items() if k in _RESPONSE_HEADERS}
        location = upstream.headers.get("location")
        if location:
            # No credential-bearing or untrusted absolute redirect can escape
            # to another host. Root-relative harness redirects retain this AUD.
            if (
                location.startswith("/")
                and not location.startswith("//")
                and "\\" not in location
                and not any(ord(char) < 32 for char in location)
            ):
                response_headers["location"] = location
            else:
                await upstream.aclose()
                note_reason(request.scope, "unsafe_redirect")
                return JSONResponse({"error": "unsafe harness redirect"}, status_code=502)
        response_headers["cache-control"] = "no-store"
        response_headers["referrer-policy"] = "same-origin"
        response_headers["x-content-type-options"] = "nosniff"
        response_headers["content-security-policy"] = "frame-ancestors 'none'"

        async def stream():
            # SSE is deliberately streamed with backpressure. Reconnects at
            # most every minute recheck edge policy; a backend revoke
            # also stops reads after the next origin chunk (keepalives are 15s).
            #
            # THE LEASE BOUNDS THE UPSTREAM READ, NEVER THE DOWNSTREAM WRITE.
            # An `asyncio.timeout` around this whole loop also covered the time
            # the task spends inside Starlette's `send` between yields, and on a
            # slow phone link (backpressure: uvicorn parks `send` on drain) the
            # deadline cancelled the task THERE, outside this generator — so the
            # TimeoutError was never caught here, the response never sent its
            # final empty chunk, and uvicorn logged "ASGI callable returned
            # without completing response". The phone saw a truncated chunked
            # body: a network ERROR instead of the clean end-of-stream its
            # rotation rule expects. Measured: a reader that stalls past the
            # deadline gets no terminator with the old shape and a complete
            # body with this one. The deadline is unchanged; it is checked
            # before every read and bounds each wait.
            deadline = time.monotonic() + self.max_stream_seconds
            chunks = upstream.aiter_raw()
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        chunk = await asyncio.wait_for(anext(chunks), remaining)
                    except StopAsyncIteration:
                        break
                    if self.revoked or time.monotonic() >= self.authorized_until:
                        break
                    yield chunk
            except (TimeoutError, httpx.HTTPError):
                pass
            finally:
                await _close_stream(upstream.aclose)

        return RelayStreamResponse(
            stream(),
            on_close=upstream.aclose,
            status_code=upstream.status_code,
            headers=response_headers,
        )

    async def websocket(self, socket: WebSocket) -> None:
        """A bounded generic WebSocket adapter; LO itself uses HTTP and SSE."""
        from websockets.asyncio.client import connect
        from websockets.exceptions import WebSocketException
        from websockets.typing import Origin

        host = socket.headers.get("host", "").lower()
        harness = self.harness(host)
        if (
            harness is None
            or self.revoked
            or time.monotonic() >= self.authorized_until
            or socket.headers.get("origin") != "https://" + host
        ):
            await socket.close(code=1008)
            return
        try:
            target = self.target(socket.scope)
            await self.verifier.verify(
                socket.headers.get(PROOF_HEADER, ""),
                host=host,
                harness_id=harness["id"],
                method="GET",
                target=target,
                body=b"",
                websocket=True,
            )
            headers = self.headers(socket.headers, host, harness)
            headers.pop("host", None)
            headers.pop("origin", None)
            # URI host supplies the checked HTTP Host while connect()'s socket
            # override ensures DNS can never redirect this to a public server.
            async with connect(
                "ws://" + host + target,
                host="127.0.0.1",
                port=harness["port"],
                proxy=None,
                origin=Origin("https://" + host),
                additional_headers=headers,
                subprotocols=socket.scope.get("subprotocols") or None,
                max_size=MAX_BODY_BYTES,
            ) as upstream:
                await socket.accept(subprotocol=upstream.subprotocol)

                async def to_origin() -> None:
                    while not self.revoked and time.monotonic() < self.authorized_until:
                        message = await socket.receive()
                        if self.revoked or time.monotonic() >= self.authorized_until:
                            return
                        if message["type"] == "websocket.disconnect":
                            return
                        data = message.get("bytes")
                        if data is None:
                            data = message.get("text", "")
                        if len(data) > MAX_BODY_BYTES:
                            return
                        await upstream.send(data)

                async def to_browser() -> None:
                    async for data in upstream:
                        if self.revoked or time.monotonic() >= self.authorized_until:
                            return
                        if isinstance(data, bytes):
                            await socket.send_bytes(data)
                        else:
                            await socket.send_text(data)

                tasks = [asyncio.create_task(to_origin()), asyncio.create_task(to_browser())]
                try:
                    await asyncio.wait(
                        tasks,
                        timeout=self.max_stream_seconds,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            jwt.PyJWTError,
            httpx.HTTPError,
            WebSocketDisconnect,
            WebSocketException,
        ):
            pass
        finally:
            try:
                await socket.close(code=1000)
            except RuntimeError:
                pass

    def app(self) -> Starlette:
        return Starlette(
            routes=[
                Route(
                    "/{path:path}",
                    self.handle,
                    methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                ),
                WebSocketRoute("/{path:path}", self.websocket),
            ]
        )

    def logged_app(self, log: RequestLog) -> Any:
        """`app()` wrapped in the bounded request log (`tunnels/request_log.py`).

        A separate entry point so the bare app — what tests and the import-graph
        pin construct — is unchanged, and only the supervised connector writes
        a log file. The loopback health probe is skipped: `lop tunnel status`
        and the desktop poll hit it, and they would crowd the phone's requests
        out of the bounded tail the status surfaces read.
        """
        return log.middleware(self.app(), skip=frozenset({"/_lop_tunnel/health"}))
