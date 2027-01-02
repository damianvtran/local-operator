"""Authenticated desktop adapters, separate from the legacy local API.

**Two sources of truth, in this order** (and only :func:`desktop_posture` reads
either, so the ordering cannot drift between callers):

1. The **spawn bearer** — the capability the Electron main process hands a
   backend IT started. That is a process-lifetime secret passed beside the
   spawn and is authoritative for the whole life of the process; a claim is
   refused while it is set. A ``serve`` launch adopts it once at start-up
   (:func:`adopt_spawn_bearer`) from an inherited descriptor
   (``LOCAL_OPERATOR_DESKTOP_TOKEN_FD``), or, for an app that predates that
   channel, from ``LOCAL_OPERATOR_DESKTOP_TOKEN``, which is then removed from
   the environment. In-process embedders and tests that never call the adopt
   step still read the environment variable directly.
2. A **claim** — ``POST /v1/desktop/claim``, the way a daemon that SOMEBODY
   ELSE started (a TUI, a terminal, launchd) hands the plane to the desktop app.
   The key is minted by :mod:`local_operator.server.registry` at startup and
   published ONLY in that daemon's ``0600`` record under the ``0700`` run
   directory, so reading it already requires the account's own file
   permissions — the same boundary the session registry's ``control_key``
   relies on. It is never returned in a response, logged, or written anywhere
   else, because the record's permissions are the entire authorization story:
   anything that can read the record can already attach to the user's sessions,
   read ``auth.db`` and run ``lop``, so the claim hands that principal no new
   class of secret. A page in a browser cannot read it (it has no filesystem
   access), and it cannot guess 256 bits. A sandboxed renderer never learns it
   either: privileged calls ride ``window.api.desktop.request`` through main,
   so only the token's SOURCE changes for the renderer — nothing about what it
   may reach.

The latch is **one-way**: ``_CLAIMED`` is set once and never cleared while the
process lives. A claim is not a session and not a lease — the desktop app that
claimed the plane keeps using the same bearer for the daemon's whole life
(routes answer 401/403 on capability failures, never by re-opening the plane),
and a second claim would silently invalidate the first app's bearer or, worse,
let a second local caller take over a plane another principal is driving: the
"one app owns this daemon" invariant the daemon-started certificate already
encodes. So a second claim is refused even when it presents the correct key.

**What a claim does to the legacy surface — it TIGHTENS it.** A standalone
daemon historically kept ``allow_origins=["*"]`` with ``allow_credentials=True``
and left the legacy control paths ungated (see ``server/app.py``), because the
boundary it tested was the same environment variable the desktop app sets. A
daemon that a TUI started therefore sat on a predictable loopback port readable
by any page the user visited. Accepting a claim puts this process into the same
managed posture the app imposes when it starts the backend itself, so
``/v1/agents``, ``/v1/jobs``, ``/v1/schedules``, ``/v1/config``,
``/v1/credentials`` and ``/v1/models`` become bearer-gated for every other
local caller, and the CORS echo is scoped to the admitted allowlist rather
than to the posture alone: once anything is admitted, a browser origin that is
not admitted gets no grant at all. An EMPTY admitted set deliberately keeps the
historical wildcard echo instead of being read as "no browser origin is
admitted", because the app-managed default installs exactly that state -- the
shipped renderer runs at ``file://``, so every request it makes carries the
opaque origin ``"null"``, and it reads ``/health`` directly as its liveness
signal. Suppressing on the empty set made the app report a healthy daemon as
down. What protects that state is the CONTROL half (``require_desktop`` on the
credential/configuration families, and the legacy boundary), not the echo. The
accepted cost is named in the design (rollout risk 1): a local ``curl`` script
against a claimed daemon starts seeing 401.

**Who may claim — the key, and never from a page.** The key is the whole
credential, and a claim carrying ``Sec-Fetch-Site`` is refused EVEN WITH the
correct key. That header is attached by the browser's fetch/XHR stack and sits
on the forbidden-header list, so page script can neither forge nor remove it:
its presence proves a browser origin. Defence in depth rather than a capability
boundary — the key is already 256 bits and unreadable from a page — but a
leaked key must not be spendable by page script, since the request that installs
an Origin puts the spender on the allowlist. The intended caller is the app's
main process, which sends none.

A native caller may still send an ``Origin`` (that is the origin it asks to
admit), and may additionally DECLARE the origins its renderer needs via the
claim route's optional ``origins`` body field (:func:`parse_claim_origins`).
That field exists because the renderer of a packaged app loads from ``file://``,
whose origin is the literal ``"null"`` this module refuses, so a claim would
otherwise have no way to admit the dev-server origin the UI is written against.
"""

from __future__ import annotations

import logging
import os
import secrets
import select
import selectors
import sys
import time
from dataclasses import dataclass
from typing import Any, NamedTuple, Sequence
from urllib.parse import urlsplit

from fastapi import HTTPException, Request

from local_operator.i18n.keys import wire_errors_desktop as _wd

logger = logging.getLogger(__name__)

#: The environment variable the desktop app injects into a backend it spawned.
#: Read HERE and nowhere else — see the module docstring, and the source-grep
#: test that keeps a future caller from growing a private second opinion.
TOKEN_ENV = "LOCAL_OPERATOR_DESKTOP_TOKEN"

#: The comma-separated origins such a backend trusts. Read here and nowhere
#: else, for the same reason. A claim ADDS to whatever this names.
ORIGINS_ENV = "LOCAL_OPERATOR_DESKTOP_ORIGINS"

#: The DESCRIPTOR channel for the same bearer: the number of an inherited, readable
#: descriptor (a pipe) that carries the token followed by a newline or EOF. The VALUE is a
#: small integer, never the secret, so it is harmless in ``ps -E``.
#:
#: WHY A DESCRIPTOR AND NOT THE ENVIRONMENT (operator ask a-772b, "Yes, fix it before this
#: ships"). macOS captures a process's environment at exec into the argument area
#: (``KERN_PROCARGS2``), and ``ps -E`` shows that block to ANY process running as the same
#: user, for the life of the process. Popping ``os.environ`` -- even ``unsetenv`` -- does not
#: touch it (measured here: the token is still listed after both). QA's cell 14 showed an
#: agent's ``bash`` tool child reading the bearer from its daemon ancestor that way and
#: approving a credential card with no person involved. So the bearer must never be in the
#: exec-time environment of the daemon at all; the only fixes are a descriptor or a 0600
#: file unlinked after reading. A descriptor matches how the desktop app already launches
#: the daemon (``child_process.spawn`` with ``stdio: "pipe"``, ``backend-service.ts``): it
#: can write the token to the child's stdin, end it, and name ``0`` here. A file would put
#: the secret on disk for a window and need a cleanup story on every crash path.
#:
#: AN APP THAT STILL USES THE ENVIRONMENT is covered without changing it: the serve launch
#: re-execs itself once onto this channel (``_relaunch_with_bearer_fd``). The app moving to
#: the descriptor only saves that one interpreter restart and closes the short window
#: before it -- the pre-exec process lives well under a second.
#:
#: The serve reload (``server/reload.py``) execs the successor with the bearer handed over
#: the SAME way -- a fresh pipe -- so a reload keeps the plane without ever re-exporting it.
TOKEN_FD_ENV = "LOCAL_OPERATOR_DESKTOP_TOKEN_FD"

#: The longest bearer this reads off the descriptor. The app's tokens are 32 random bytes as
#: hex (64 chars, ``randomBytes(32).toString("hex")`` in the app's ``backend-service.ts``);
#: the bound only keeps a misbehaving writer from making boot read forever. Reaching it with
#: no newline is a FAILURE, never a truncation (#3039 review m-2 / QA Q3): adopting the first
#: 4096 bytes opened the plane on a token the launcher never meant.
_TOKEN_FD_MAX_BYTES = 4096

#: The shortest bearer either channel adopts (#3039 review m-2). A writer that dies part-way
#: through leaves a PREFIX of the real token followed by EOF, and a 10-character prefix was
#: adopted and answered 200. Sixteen characters rejects a torn write of any real token while
#: still admitting the short synthetic tokens the UI repo's evidence rigs launch with
#: (``rig-token-not-a-secret``); the app's own are 64.
_TOKEN_MIN_CHARS = 16

#: Upper bound on a restored claim key carried over a ready-successor handoff.
#: Real keys are 43-char ``secrets.token_urlsafe(32)`` values; this bound keeps
#: malformed control-frame payloads from installing arbitrary blobs.
_CLAIM_KEY_MAX_CHARS = 512

#: How long boot waits for the writer to deliver the line, on platforms where the wait can
#: be bounded (POSIX ``poll``, or a :mod:`selectors` selector where ``poll`` is missing --
#: never ``select()``, which refuses any descriptor at or above ``FD_SETSIZE``). A spawner
#: that names a descriptor and never writes is a bug on its side; the daemon then boots
#: with the plane CLOSED rather than hanging.
_TOKEN_FD_TIMEOUT_S = 10.0

#: The bearer adopted at serve start-up (descriptor, or the scrubbed environment fallback).
#: ``None`` until :func:`adopt_spawn_bearer` runs, so in-process embedders and the test
#: suite keep reading the environment exactly as before.
_SPAWN_BEARER: str | None = None


class DesktopPosture(NamedTuple):
    """The desktop plane's live authorization state, as one value.

    ``token`` is the bearer that opens the plane (the env capability when the
    app started this daemon, the accepted claim key otherwise) and ``""`` when
    the plane is closed. ``origins`` is the Origin allowlist in force, which is
    the environment's list UNIONED with the origins the accepted claim
    installed (its own ``Origin`` header and whatever it declared).

    An allowlist that is EMPTY while ``enabled`` is true is what
    ``require_desktop`` reads as "no browser origin is admitted": an
    Origin-bearing request reaching a gated family is refused. It is NOT read
    that way by the CORS echo suppressor, which needs a non-empty set to have
    anything to admit -- an allowlist-less daemon keeps its historical wildcard
    echo, because the shipped renderer reads ``/health`` cross-origin from a
    ``file://`` document and would otherwise report a live daemon as down.

    A pair rather than two functions so that a caller cannot read the bearer
    and the allowlist from two different moments — the boundary middleware and
    the Origin check both need this to describe ONE posture.
    """

    token: str
    origins: frozenset[str]

    @property
    def enabled(self) -> bool:
        """Whether anything governs the plane (env capability or accepted claim)."""
        return bool(self.token)


@dataclass(frozen=True)
class _Claim:
    """The one accepted claim: the key it was proved with, and its origins."""

    key: str
    origins: frozenset[str]


#: One-way latch (see the module docstring). ``None`` until a claim is accepted.
_CLAIMED: _Claim | None = None


def _parse_origins(raw: str) -> frozenset[str]:
    """The allowlist an environment string names, in the historical dialect.

    ``"null"`` and blanks are dropped: a null origin is the literal string a
    sandboxed document (``srcdoc``, a ``data:`` URL) gets, and admitting it
    would hand every opaque-origin document the plane.
    """
    return frozenset(
        item.strip() for item in raw.split(",") if item.strip() and item.strip() != "null"
    )


def desktop_posture(*, _ignore_claim: bool = False) -> DesktopPosture:
    """The bearer and Origin allowlist governing the desktop plane RIGHT NOW.

    The ONE predicate for "is the desktop plane open", read by every gate:
    the routers' ``require_desktop`` dependency, the legacy control boundary,
    the validation-error shaper, the CORS echo suppressor and the public
    ``/v1/capabilities`` signal. Before this existed, each of them tested the
    environment variable itself, so a claim that turned the routers on but not
    the legacy gate (or the CORS suppressor) was a live possibility — the shape
    of the bug this replaces: the same question answered in seven places.

    The environment wins when it is set: a backend the app itself started is
    already under its control, and a claim against it is refused rather than
    silently installed beside it. Otherwise an accepted claim governs, and the
    env origins (if any) stay in force alongside the claimed origin.
    """
    env_token = _SPAWN_BEARER or os.environ.get(TOKEN_ENV, "")
    env_origins = _parse_origins(os.environ.get(ORIGINS_ENV, ""))
    if env_token:
        return DesktopPosture(token=env_token, origins=env_origins)
    if not _ignore_claim:
        claimed = _CLAIMED
        if claimed is not None:
            return DesktopPosture(token=claimed.key, origins=env_origins | claimed.origins)
    return DesktopPosture(token="", origins=env_origins)


def _readable_within(fd: int, timeout_s: float) -> bool:
    """Whether ``fd`` has data (or EOF/hang-up) within ``timeout_s`` seconds.

    Not ``select.select``: it raises ``ValueError`` for any descriptor >= ``FD_SETSIZE``
    (1024), and a serve spawned under a parent holding many descriptors -- or a long CI
    process -- inherits a bearer descriptor numbered above that, so the plane stayed CLOSED
    ("desktop bearer descriptor is unreadable"). ``poll`` has no such ceiling and, like
    ``select``, reports a regular file as readable (epoll would refuse to register one), so
    it is preferred; :mod:`selectors` covers a POSIX build without ``poll``. Any revent --
    including ``POLLHUP``/``POLLNVAL`` -- counts as readable so the following ``os.read``
    reports EOF or the real error instead of the wait timing out.
    """
    if hasattr(select, "poll"):
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        # poll() takes milliseconds; round up so a sub-millisecond remainder still waits.
        return bool(poller.poll(max(1, int(timeout_s * 1000 + 0.999))))
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        return bool(selector.select(timeout_s))


def _read_bearer_fd(fd: int) -> str:
    """The bearer line off an inherited descriptor, then the descriptor is closed.

    Reads to the first newline or EOF, bounded in size and (on POSIX) in time. Any failure --
    no data in time, an unreadable descriptor, the size cap reached with no newline, an empty
    or too-short line -- yields ``""`` and logs why. The plane then stays CLOSED: every desktop
    route answers 503 and ``/v1/capabilities`` reports ``desktop_available: false`` (the
    ``require_desktop`` refusal for a backend no app governs), not 401 -- the app reads it as
    "not started by the desktop app" rather than "unpaired" (#3039 review m-1 / QA Q2).
    """
    data = b""
    try:
        deadline = time.monotonic() + _TOKEN_FD_TIMEOUT_S
        while b"\n" not in data and len(data) < _TOKEN_FD_MAX_BYTES:
            if os.name == "posix":
                left = deadline - time.monotonic()
                if left <= 0 or not _readable_within(fd, left):
                    logger.warning("desktop bearer descriptor delivered nothing in time")
                    return ""
            chunk = os.read(fd, _TOKEN_FD_MAX_BYTES - len(data))
            if not chunk:
                break
            data += chunk
    # ValueError: a descriptor number the wait cannot register (e.g. negative). The wait no
    # longer uses select(), whose FD_SETSIZE ceiling made every fd >= 1024 land here.
    except (OSError, ValueError):
        logger.warning("desktop bearer descriptor is unreadable", exc_info=True)
        return ""
    finally:
        _retire_descriptor(fd)
    if b"\n" not in data and len(data) >= _TOKEN_FD_MAX_BYTES:
        logger.warning(
            "desktop bearer descriptor sent %d bytes with no newline; desktop plane stays closed",
            len(data),
        )
        return ""
    return _usable_bearer(data.split(b"\n", 1)[0].decode("utf-8", "replace").strip(), "descriptor")


def _usable_bearer(token: str, source: str) -> str:
    """``token`` when it is long enough to be a whole bearer, else ``""`` with a warning.

    One floor for both channels, so the environment fallback can never hand its successor
    (:func:`_relaunch_with_bearer_fd`) a value the descriptor read would then refuse. The
    empty case is logged too (QA Q4): an empty pipe was the one silent way to a closed plane.
    """
    if not token:
        logger.warning("desktop bearer %s was empty; desktop plane stays closed", source)
        return ""
    if len(token) < _TOKEN_MIN_CHARS:
        logger.warning(
            "desktop bearer from the %s is %d characters, under the %d minimum; desktop plane "
            "stays closed",
            source,
            len(token),
            _TOKEN_MIN_CHARS,
        )
        return ""
    return token


def _retire_descriptor(fd: int) -> None:
    """Close a consumed bearer descriptor -- or, for a standard stream, point it at /dev/null.

    The app writes the token to the child's STDIN (``fd 0``). Closing a standard stream would
    let the next ``open``/``socket`` take that number, and anything that later reads "stdin"
    or hands it to a child would get an unrelated file; ``/dev/null`` keeps the slot occupied
    and empty, the same stdin a detached daemon has always had.
    """
    try:
        if fd <= 2:
            null = os.open(os.devnull, os.O_RDONLY)
            try:
                os.dup2(null, fd)
            finally:
                os.close(null)
        else:
            os.close(fd)
    except OSError:
        pass


def adopt_spawn_bearer() -> None:
    """Take the spawner's bearer into process memory and out of the environment. Serve only.

    Called once, first thing in a ``serve`` launch, before anything can spawn. Two channels:

    * :data:`TOKEN_FD_ENV` names a descriptor -- the channel that keeps the bearer out of the
      exec-time environment (see that constant for why only this closes ``ps -E``);
    * :data:`TOKEN_ENV` is the COMPATIBILITY fallback for a desktop app that still passes the
      token in the environment (every shipped app up to the one that learns the descriptor).
      It is popped from ``os.environ`` at once so no child and no reload re-exports it, and
      then -- because popping cannot touch the exec-time block ``ps -E`` reads -- a real
      launch REPLACES ITSELF once (:func:`_relaunch_with_bearer_fd`): same pid, same argv,
      same stdio, the bearer moved onto a pipe. So an app that never changes still gets a
      daemon whose exec-time environment holds no bearer. Where that re-exec cannot happen
      (Windows, an in-process embedder, a failed exec) the bearer is still adopted and the
      residual is stated rather than hidden: the value stays in THIS process's exec-time
      block until the app moves to the descriptor.

    The descriptor wins when both are set. Both names are removed from ``os.environ`` either
    way, and WHENEVER :data:`TOKEN_ENV` was present the process re-execs -- also when the
    descriptor branch was taken, and also when nothing was adopted (#3039 review M-1 / QA Q1).
    A launcher that sets both names is the likeliest migration shape (an app that adds the
    descriptor but keeps the variable for older cores), and returning from the descriptor
    branch left the value in this process's exec-time block for its whole life, readable by
    a tool child through ``ps -E``. After a failed read the successor carries no bearer at all
    and the plane stays closed, but the value is still gone from the block.

    Idempotent: a second call finds nothing left to adopt and keeps the first bearer.
    """
    global _SPAWN_BEARER
    named_fd = os.environ.pop(TOKEN_FD_ENV, "")
    env_token = os.environ.pop(TOKEN_ENV, "")
    token = ""
    if named_fd:
        try:
            token = _read_bearer_fd(int(named_fd))
        except ValueError:
            logger.warning(
                "%s is not a descriptor number; desktop plane stays closed", TOKEN_FD_ENV
            )
    elif env_token:
        token = _usable_bearer(env_token, "environment")
    if token:
        _SPAWN_BEARER = token
    if env_token:
        # Never returns when it re-execs; the successor adopts the bearer off the pipe, or
        # (nothing adopted) finds neither name and keeps the plane closed.
        _relaunch_with_bearer_fd()


def has_adopted_spawn_bearer() -> bool:
    """A serve launch credential, never a claim or an environment fallback read."""
    return bool(_SPAWN_BEARER)


#: The ``-c`` program the desktop app launches its managed backend with
#: (``SERVE_ENTRYPOINT`` in the app's ``src/main/backend/owned-serve-launch.ts``). Matched
#: as a substring so a launcher that adds an import in front still counts.
_DESKTOP_SERVE_PROGRAM = "from local_operator.cli import main"


def _relaunchable_argv() -> list[str] | None:
    """The argv to re-exec this process with, or ``None`` when a re-exec is not safe.

    WHY A PREDICATE AT ALL: ``cli.main()`` is also called IN-PROCESS -- by the test suite and
    by rigs -- and an unguarded ``execve`` there replaces pytest itself (the failure
    ``procname.is_own_launch`` documents). So this re-execs only a process that really is a
    launch of this product: ``procname.is_own_launch`` answers that from what is RUNNING (the
    console script, or a ``-m`` of a module inside this package), so no interpreter flag can
    move the answer. The desktop app's ``-c`` program is the exception, handled here instead:
    ``is_own_launch`` refuses ``-c`` on purpose (branding would change ``sys.executable``;
    this re-exec does not -- it execs ``sys.executable`` itself, so the app's identity probe
    still matches).

    POSIX only: ``os.execve`` on Windows starts a NEW process and exits the old one, which
    would orphan the app's ``ChildProcess`` handle, and the ``ps -E`` exposure it closes is
    the macOS/BSD ``KERN_PROCARGS2`` / Linux ``/proc/<pid>/environ`` shape.
    """
    from local_operator.server import serve_qos

    return serve_qos._relaunchable_argv()


def _relaunch_with_bearer_fd() -> None:
    """Re-exec this serve launch with the adopted bearer on a pipe instead of the environment.

    THE ONLY WAY TO EMPTY THE EXEC-TIME BLOCK IS A NEW EXEC. macOS copies the environment
    into the argument area at ``execve`` and ``ps -E`` reads that copy for the process's
    whole life; ``os.environ.pop`` and ``unsetenv`` change libc's view only. So the process
    execs itself once, with an environment that names a descriptor instead of the value.

    WHAT IS PRESERVED, and why the desktop app cannot tell: ``execve`` keeps the pid (the
    app's ``ChildProcess`` handle and its ``exitCode`` stay this process's), the cwd and
    every inheritable descriptor -- stdin/stdout/stderr, the app's log pipes -- and argv is
    the interpreter's own launch line (``sys.orig_argv``), so ``sys.executable`` and the
    ``-c`` program are byte-identical. It runs before the login-shell probe, the listener and
    any thread, so nothing is lost but one interpreter start (~0.2-0.4 s, once per daemon).

    LOOP-FREE BY CONSTRUCTION: the successor's environment has no :data:`TOKEN_ENV`, so its
    :func:`adopt_spawn_bearer` never re-execs. With a bearer adopted it names the pipe; with
    none (a failed descriptor read, a refused token) it names nothing, so the plane is closed
    in the successor exactly as it was here -- the exec still runs, because scrubbing the
    block is the point even when there is nothing to hand on.

    Returns normally (bearer kept in memory, residual as documented) when the launch is not
    re-execable or the exec fails -- a daemon that keeps the plane is better than one that
    cannot start.
    """
    argv = _relaunchable_argv()
    if argv is None:
        return
    bearer_env, bearer_fd = spawn_bearer_handoff()
    try:
        os.execve(sys.executable, argv, {**os.environ, **bearer_env})
    except OSError:
        logger.warning(
            "could not re-exec serve to move the desktop bearer off the environment; "
            "it stays readable in this process's exec-time environment",
            exc_info=True,
        )
    finally:
        # Reached only on a failed exec: the pipe was this attempt's.
        if bearer_fd is not None:
            os.close(bearer_fd)


def spawn_bearer_handoff() -> tuple[dict[str, str], int | None]:
    """Environment additions and an inheritable read descriptor carrying the adopted bearer.

    For an ``execve`` successor of THIS process (the serve reload): a fresh pipe holds the
    bearer and a newline, its write end is already closed, and the returned mapping names
    the read end under :data:`TOKEN_FD_ENV`. The caller must close the descriptor if its
    exec fails. ``({}, None)`` when nothing was adopted (a claimed or standalone daemon,
    whose bearer lives in the run record, not in the environment).
    """
    if not _SPAWN_BEARER:
        return {}, None
    read_end, write_end = os.pipe()
    try:
        # One write of well under PIPE_BUF: it cannot block or split.
        os.write(write_end, _SPAWN_BEARER.encode("utf-8") + b"\n")
    finally:
        os.close(write_end)
    os.set_inheritable(read_end, True)
    return {TOKEN_FD_ENV: str(read_end)}, read_end


def _is_non_browser_caller(request: Request) -> bool:
    """Whether this request demonstrably did NOT come from a web page.

    ``Sec-Fetch-Site`` is added by the browser fetch/XHR stack itself and sits
    on the forbidden-header list, so page script can neither remove nor forge
    it. Its absence is therefore positive evidence of a native caller (Electron
    main, the dev proxy, curl), which is what lets an Origin-less request be
    admitted without reopening the allowlist bypass to a browser.
    """
    return "sec-fetch-site" not in request.headers


def _require_allowed_origin(request: Request, allowed: frozenset[str]) -> None:
    """The Origin / ``Sec-Fetch-Site`` rule, shared by every way into the plane."""
    origin = request.headers.get("origin")
    if origin is not None:
        if origin not in allowed:
            raise HTTPException(
                # i18n: ignore pairing refusal; client classifies by status,
                # never the body
                403,
                "This origin cannot access desktop controls.",
            )
    elif allowed and not _is_non_browser_caller(request):
        # An ABSENT Origin used to skip the check entirely, so a caller that
        # simply omitted the header bypassed the allowlist (code review 4).
        #
        # It cannot become an unconditional "Origin required", because the two
        # first-class callers legitimately send none: Electron main fetches
        # from the main process, and the dev proxy forwards server-side. Both
        # are non-browser agents, for whom Origin is not a security signal.
        #
        # What a BROWSER cannot forge is the absence of `Sec-Fetch-Site`: it is
        # attached by the fetch/XHR stack to every request a page makes and is
        # on the forbidden-header list, so script cannot remove or spoof it. A
        # request carrying it is browser-originated and must present an
        # allowed Origin; one without it is a native client, which the bearer
        # below still authenticates.
        raise HTTPException(
            # i18n: ignore pairing refusal; client classifies by status, never
            # the body
            403,
            "This origin cannot access desktop controls.",
        )


def request_own_origins(request: Request) -> frozenset[str]:
    """The origins a page served BY THIS DAEMON would present, from its ``Host``.

    Trustworthy only because ``host_admission`` (``server/app.py``) has already
    refused every ``Host`` that is not an IP literal, ``localhost`` or the bound
    name, so a DNS-rebinding page -- the one actor that could otherwise be
    "same-origin" with a name of its choosing -- never gets this far. Both
    schemes are listed: the daemon itself speaks plain HTTP, but an operator's
    own TLS port-forward in front of it presents ``https://`` with the same
    authority, and that page is exactly as local as the plain one. Lower-cased
    because browsers serialise the Origin host lower-case while a hand-typed
    ``Host`` need not be.
    """
    host = (request.headers.get("host") or "").strip().lower()
    if not host:
        return frozenset()
    return frozenset({f"http://{host}", f"https://{host}"})


def standalone_write_admitted(request: Request, allowed: frozenset[str]) -> bool:
    """Whether a state-changing request may reach a STANDALONE daemon's handler.

    THREAT MODEL. A standalone ``local-operator serve`` (no desktop bearer, no
    accepted claim) authenticates nobody: every native client on the machine --
    curl, scripts, the CLI -- is trusted the way a user's own shell is. What
    that posture must NOT trust is a web page. Any site the user visits can fire
    a "simple" cross-origin request (``text/plain`` POST, a form submit) at a
    predictable loopback port without a preflight, and Chrome's Local Network
    Access prompt, once granted to a site, lets it go further; sandboxed iframes
    and ``data:`` documents present the opaque origin ``"null"``. Those requests
    reach the handler even when the CORS layer later refuses to let the page
    READ the reply, so withholding CORS alone does not stop the write.

    The browser marks its own requests in ways page script cannot undo:
    ``Origin`` on every non-GET request, and ``Sec-Fetch-Site`` (forbidden
    header, see :func:`_is_non_browser_caller`). So this admits:

    * a native caller -- neither header present;
    * a page this daemon itself served (Origin equals the request's own,
      already Host-admitted, authority) -- e.g. ``/docs``;
    * an origin the operator named in :data:`ORIGINS_ENV` -- the escape hatch
      for a dev renderer or an extension talking to a standalone daemon;
    * an Origin-less browser request the browser itself labels
      ``same-origin`` or ``none`` (user-initiated navigation).

    and refuses everything else, ``"null"`` included (``_parse_origins`` never
    lets ``"null"`` into ``allowed``, so it cannot be allowlisted by accident).

    OUT OF SCOPE: other OS accounts on the same host. They are native callers
    and indistinguishable from the owner's curl at this layer; that is a known
    limitation of the standalone posture (docs/API_FILESYSTEM_BOUNDARIES.md
    "Trust model", SECURITY.md), not something an Origin rule can close.
    """
    origin = request.headers.get("origin")
    if origin is None:
        if _is_non_browser_caller(request):
            return True
        return request.headers.get("sec-fetch-site", "").strip().lower() in {"same-origin", "none"}
    if origin in allowed:
        return True
    return origin.strip().lower() in request_own_origins(request)


async def require_desktop(request: Request) -> None:
    """Open the desktop plane to this request, or raise the refusal.

    Written on :func:`desktop_posture`, so an accepted claim opens every route
    that depends on this exactly as the environment capability does. The Origin
    allowlist check and the ``Sec-Fetch-Site`` distinction are unchanged: a
    claim adds its caller's origin to the allowlist, it does not remove the
    requirement to be on it.

    Declared ``async def`` so FastAPI resolves ``Depends(require_desktop)``
    directly on the event loop instead of hopping onto AnyIO's worker
    threadpool on every HTTP request (all checks here are pure in-memory).
    """
    posture = desktop_posture()
    if not posture.enabled:
        raise HTTPException(
            # i18n: ignore pairing refusal; client classifies by status, never
            # the body
            503,
            "Desktop controls require a backend started by the desktop app.",
        )
    _require_allowed_origin(request, posture.origins)
    supplied = request.headers.get("authorization", "")
    expected = f"Bearer {posture.token}".encode("utf-8")
    if not secrets.compare_digest(supplied.encode("utf-8"), expected):
        raise HTTPException(
            # i18n: ignore pairing refusal; client classifies by status, never
            # the body
            401,
            "Desktop authorization is required.",
        )


def _claim_origin(request: Request) -> str | None:
    """The Origin a claim installs, or the refusal that stops it.

    Deliberately NOT :func:`_require_allowed_origin`, because that rule refuses
    any origin it does not already trust and the claim is the one request whose
    whole purpose is to ADD one: requiring the app's origin to be pre-trusted
    would refuse every desktop app that did not start this daemon — the only
    caller this route exists for. The gate here is the record's 256-bit key,
    which a page cannot read; the Origin is the VALUE being installed, not the
    credential, and the holder of the key could open the plane with the bearer
    alone in any case.

    What is still refused, and each for its own reason:

    * a request carrying ``Sec-Fetch-Site`` — a page cannot claim at all, with
      or without an Origin and with or without the key (see the module
      docstring). Checked FIRST and unconditionally: it is the one signal page
      script cannot forge, so it must not be reachable only down the
      "Origin absent" branch, which is how a page-shaped claim was admitted;
    * ``"null"`` — an opaque origin names EVERY ``srcdoc`` document and ``data:``
      URL rather than one application, so installing it would admit strictly
      more than the app that asked;
    * an origin the operator's own environment list excludes — that list is a
      deliberate narrowing by whoever started the daemon.
    """
    if not _is_non_browser_caller(request):
        raise HTTPException(
            # i18n: ignore pairing refusal; client classifies by status, never
            # the body
            403,
            "This origin cannot access desktop controls.",
        )
    origin = request.headers.get("origin")
    if origin is None:
        return None
    allowed = desktop_posture().origins
    if origin == "null" or (allowed and origin not in allowed):
        raise HTTPException(
            # i18n: ignore pairing refusal; client classifies by status, never
            # the body
            403,
            "This origin cannot access desktop controls.",
        )
    return origin


def parse_claim_origins(declared: Sequence[object]) -> frozenset[str]:
    """The origins a claim declares for its renderer, or the refusal that stops it.

    The claim body's optional ``origins`` list is how an app admits the origin
    its renderer is served from — the packaged app's ``file://`` origin is the
    literal ``"null"`` this module refuses, so without this the only way in
    would be the caller's own ``Origin`` header, which a native caller does not
    send. The caller holds the 256-bit record key, so it is already trusted to
    manage this plane; the list is validated as INPUT, not authorised as a
    principal.

    Each entry must be a plain origin: an ``http``/``https`` scheme, a host,
    and nothing else. Refused, each with its own sentence, because the caller
    here is the one legitimate caller — a vague "invalid origin" would only
    cost it a debugging round-trip while telling an unauthenticated prober
    nothing it could not already guess:

    * a non-string entry;
    * ``"null"`` — the opaque origin, refused for the reason above;
    * ``"*"`` — a wildcard would reopen the whole drive-by-page surface this
      claim exists to close, since it makes every origin admitted;
    * anything ``urlsplit`` cannot read as an absolute ``http(s)`` origin
      (including a bare hostname, ``file://``, or an empty string);
    * anything carrying a path, query or fragment — an Origin header never has
      one, and accepting it would install a value no browser will ever send,
      so the app would appear to be allowlisted while matching nothing;
    * an origin the operator's ``ORIGINS_ENV`` list excludes, refused with the
      same ``403`` its header-borne twin gets: that list is the operator's own
      narrowing, and a body field must not be a way around it.
    """
    allowed = desktop_posture().origins
    parsed: set[str] = set()
    for item in declared:
        if not isinstance(item, str):
            raise HTTPException(400, _wd.claim_origin_not_string().envelope())
        if item == "null":
            raise HTTPException(400, _wd.claim_origin_null().envelope())
        if item == "*":
            raise HTTPException(400, _wd.claim_origin_wildcard().envelope())
        parts = urlsplit(item)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise HTTPException(400, _wd.claim_origin_not_absolute().envelope())
        if parts.path not in {"", "/"} or parts.query or parts.fragment:
            raise HTTPException(400, _wd.claim_origin_not_plain().envelope())
        if allowed and item not in allowed:
            raise HTTPException(
                403,
                _wd.claim_origin_outside_configured().envelope(),
            )
        parsed.add(item)
    return frozenset(parsed)


def accept_claim(
    request: Request, *, published_key: str, declared_origins: Sequence[object] = ()
) -> None:
    """Accept THE single claim on this process's desktop plane, or raise.

    Called only by ``POST /v1/desktop/claim``, which is deliberately NOT behind
    :func:`require_desktop` — it is the way in while the plane is unclaimed,
    and a claim route gated on an unclaimed plane is a deadlock the design
    calls out by name. The Origin rule it applies is therefore its own
    (:func:`_claim_origin`), stricter about what may be INSTALLED than
    :func:`require_desktop` is about what may be reached. It is stricter about
    the unforgeable ``Sec-Fetch-Site`` signal too: ``require_desktop`` refuses a
    browser-shaped request that withholds its Origin, while a claim refuses any
    browser-shaped request at all, since the intended caller is main.

    The key is compared with :func:`secrets.compare_digest` against the value
    published in this daemon's record, exactly as a session's ``control_key``
    is checked. What the caller may see on refusal is a status and nothing
    else: no partial match, no length, no echo of the submitted value.

    ``declared_origins`` is the claim body's optional list of extra origins to
    admit (see :func:`parse_claim_origins`); it is validated here rather than in
    the route so that the one function deciding what may be INSTALLED decides it
    for every source of an origin.

    Refusals, in the order they are decided:

    * ``403`` — an origin that cannot be installed at all (see
      :func:`_claim_origin`), including one the operator's configured list
      excludes.
    * ``400`` — a malformed declaration in the claim body (see
      :func:`parse_claim_origins`).
    * ``409`` — the plane is ALREADY governed: by the environment (the app
      started this daemon, so there is nothing to claim) or by an accepted
      claim (the latch is one-way; see the module docstring). Deliberately not
      a ``401``: the caller is not being asked for a different key, it is being
      told this plane is not its to claim.
    * ``503`` — no key was published, which means this process booted without
      announcing an address and so wrote no record at all. Without the record
      there is no way to hand a caller the key, and therefore no claim: the
      key's only lawful channel is the record.
    * ``401`` — the presented key does not match the published one.
    """
    global _CLAIMED
    origin = _claim_origin(request)
    declared = parse_claim_origins(declared_origins)
    if desktop_posture().enabled:
        raise HTTPException(409, _wd.plane_already_controlled().envelope())
    if not published_key:
        raise HTTPException(503, _wd.claim_key_unpublished().envelope())
    supplied = request.headers.get("authorization", "")
    expected = f"Bearer {published_key}".encode("utf-8")
    if not secrets.compare_digest(supplied.encode("utf-8"), expected):
        raise HTTPException(401, _wd.claim_authorization_required().envelope())
    # The caller's own Origin joins the allowlist — the literal "null" and an
    # origin off a configured list never get this far — as do whatever origins
    # the body declared for its renderer. A native caller (Electron main) sends
    # no Origin; the ``Sec-Fetch-Site`` rule above admits it, and every later
    # request it makes is admitted by the bearer.
    installed = frozenset() if origin is None else frozenset({origin})
    _CLAIMED = _Claim(key=published_key, origins=installed | declared)


def claimed_handoff_payload() -> dict[str, Any] | None:
    """Serializable claimed desktop state for a ready-successor ``COMMIT`` frame.

    Returns ``None`` when an env/spawn bearer governs the plane (that bearer
    crosses on an inherited pipe via :func:`spawn_bearer_handoff`, never JSON)
    or when this daemon has not been claimed. Otherwise returns
    ``{"key": ..., "origins": [...]}`` so a ready successor can take over an
    adopted daemon's claimed plane with zero ``503``s or re-claim delay.

    Intended ONLY for the private ``0700`` peer-PID- & token-verified Unix
    handoff control socket — never logged, never placed in argv or environment.
    """
    if desktop_posture(_ignore_claim=True).enabled:
        return None
    claimed = _CLAIMED
    if claimed is None:
        return None
    return {"key": claimed.key, "origins": sorted(claimed.origins)}


def adopted_claim_key() -> str:
    """Active claim key when this daemon is governed by a claim, else ``""``.

    Returns ``""`` whenever an env/spawn bearer governs the plane or no claim
    is active. Used by :func:`local_operator.server.registry.build_record` so a
    ready successor that restored an incumbent's claimed plane publishes
    ``desktop=True`` alongside that same ``claim_key``.
    """
    if desktop_posture(_ignore_claim=True).enabled:
        return ""
    claimed = _CLAIMED
    return claimed.key if claimed is not None else ""


def restore_claimed_handoff(key: str, origins: Sequence[object] = ()) -> bool:
    """Install a claimed desktop plane handed over by a retiring predecessor.

    Fail-closed: refuses if an env/spawn bearer is active, if ``_CLAIMED`` is
    already set (preserving the one-way latch), if ``key`` is malformed or out
    of length bounds, or if ``origins`` fails :func:`parse_claim_origins`
    (which also enforces any operator-configured ``ORIGINS_ENV`` narrowing).
    Never logs ``key``.
    """
    global _CLAIMED
    if _CLAIMED is not None or desktop_posture(_ignore_claim=True).enabled:
        return False
    if (
        not isinstance(key, str)
        or not key
        or key != key.strip()
        or any(c.isspace() for c in key)
        or len(key) < _TOKEN_MIN_CHARS
        or len(key) > _CLAIM_KEY_MAX_CHARS
    ):
        logger.warning("desktop claim handoff refused: invalid claim key format")
        return False
    if not isinstance(origins, Sequence) or isinstance(origins, (str, bytes)):
        logger.warning("desktop claim handoff refused: origins must be a sequence")
        return False
    try:
        parsed_origins = parse_claim_origins(origins)
    except HTTPException as exc:
        logger.warning(
            "desktop claim handoff refused: invalid origin allowlist (status=%d)",
            exc.status_code,
        )
        return False
    _CLAIMED = _Claim(key=key, origins=parsed_origins)
    return True
