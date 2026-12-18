"""The secret broker daemon: holds the master key in RAM, serves it to kin.

Design reference: ``docs/design/secret-store.md`` §2.1, §2.3, §6, §12, §13.

**What the daemon is for, precisely, because it differs by tier.** In the
default ``keyfile`` tier the master key is on disk and a broker adds no
at-rest secrecy — a process that reads the key file still wins, exactly as
§8's table says. What it adds there is the §6 redaction ordering and an audit
trail that records the peer. In the opt-in ``passphrase`` tier the key exists
on disk only scrypt-wrapped, the unwrapped copy lives solely in this process's
memory, and that memory is protected by the one real kernel boundary available
(``task_for_pid`` denied, ``lldb`` blocked behind a ``SecurityAgent`` prompt —
spikes 3 and 5). Only in that tier does the broker convert "a script reads the
key file" into "a script must impersonate a lop session or raise a password
dialog on the operator's screen". Both claims are stated in the CLI's
``status`` output; neither may be widened.

**Threads, not asyncio, and why that is not the #401 hazard.** ``AGENTS.md``
records a blocking ``flock`` deadlocking the session's event loop. That lesson
binds the CLIENT, which runs inside a session process and therefore uses hard
timeouts and a non-blocking lock (see :mod:`local_operator.secrets.client`).
This daemon is a SEPARATE process with no event loop to block, so a thread per
connection is the simple correct shape. The rule preserved here is the one
that generalises: no lock is ever held across an operation that can block for
an unbounded time. The registry lock guards dictionary mutation only and is
never held while doing socket I/O.

**In-flight requests survive shutdown.** ``stop()`` closes the listening socket
so no new work is accepted, then joins the worker threads, so a retrieval that
has already been authorized completes rather than being severed halfway — a
severed retrieval is the case that would leave a caller unable to tell "denied"
from "died", which §13 requires never to be ambiguous.
"""

from __future__ import annotations

import errno
import hmac
import logging
import os
import signal
import socket
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from local_operator.secrets.errors import BrokerUnavailable, SecretStoreError
from local_operator.secrets.peer import (
    PEER_AUTHENTICATION_SUPPORTED,
    PeerAuthenticationUnavailable,
    ProcessIdentity,
    authorize_by,
    broker_unsupported_reason,
    parent_pid,
    peer_identity,
    process_info,
)
from local_operator.secrets.protocol import (
    BROKER_BIND_REFUSED_EXIT_CODE,
    MAX_SOCKET_PATH,
    PROTOCOL_VERSION,
    ROLL_WAIT_S,
    ProtocolError,
    decode_bytes,
    encode_bytes,
    ensure_runtime_dir,
    lock_path,
    recv_frame,
    send_frame,
    socket_path,
)

logger = logging.getLogger(__name__)

#: How long the broker waits for a session to acknowledge a redaction notice
#: before serving the value anyway. See :meth:`SecretBroker._notify_session`
#: for why serving anyway is the correct failure mode rather than denying.
NOTIFY_ACK_TIMEOUT_S = 2.0

#: How long a connection may sit without sending a complete request. Bounds a
#: peer that connects and then stalls — accidentally (a wedged agent) or
#: deliberately — from occupying a worker thread forever.
REQUEST_TIMEOUT_S = 10.0

#: Idle shutdown. The broker exits when no session has been registered and
#: nothing has asked it for anything for this long, so a machine that ran one
#: ``lop secret get`` an hour ago is not left with a daemon holding a key.
#: Deliberately NOT applied while any session is registered: in passphrase mode
#: an exit costs the operator a re-unlock, and §2.3 promises once per boot.
IDLE_SHUTDOWN_S = 30 * 60.0

#: Ceiling on concurrently served connections. The real workload is ~10
#: sessions (§4); this bounds a runaway or hostile caller from spawning
#: unbounded threads while leaving generous headroom.
MAX_WORKERS = 64

#: Ceiling on registered sessions, budgeted SEPARATELY from ``MAX_WORKERS``
#: (review R4). A session watcher is long-lived while a request worker is
#: short-lived, so drawing both from one pool let 64 registrations starve every
#: legitimate caller — measured, and a denial of the operator's entire
#: credential set in passphrase mode. The operator runs ~10 sessions (§4); 32
#: is generous headroom for that and still far below the worker budget, so a
#: full session table can never consume the capacity requests need.
MAX_SESSIONS = 32

#: Unlock backoff after a wrong passphrase: first delay, and the ceiling.
#: `unlock` is reachable without ancestry (it authenticates by passphrase), so
#: it is an online oracle unless a wrong guess costs increasing time (R6).
UNLOCK_BACKOFF_BASE_S = 0.25
UNLOCK_BACKOFF_MAX_S = 8.0

#: How long a SUCCESSOR broker (one started by ``secrets.roll.roll_broker``)
#: HOLDS a data request whose ancestry reaches a session that was registered with
#: its predecessor but has not re-registered here yet.
#:
#: WHY A HOLD EXISTS AT ALL. Between the atomic rename that makes the successor
#: authoritative and the moment each live session notices its old channel closed
#: and registers afresh, a session's descendant may ask the NEW broker for a
#: value. Deciding immediately would deny it (no registered ancestor yet), and in
#: the keyfile tier ``access.retrieve_secret`` turns a denial into an UNNOTIFIED
#: local decrypt — the §6 redaction ordering lost exactly at an update. Holding
#: closes that window without trusting anything from the old broker: the hold
#: never grants, it only waits for the session to authenticate itself afresh.
#:
#: **Derived, not picked (review CR1, #4389 R3-2).** A held request is answered
#: only after the hold AND the redaction notice (``NOTIFY_ACK_TIMEOUT_S``, longer
#: when it queues behind the session's write lock), and the whole of that must
#: land inside the CLIENT'S budget. Since #4389 that budget is not the 10 s
#: request timeout but ``protocol.ROLL_WAIT_S`` (8 s): every phase of a read that
#: met a roll is clipped to it, so a hold derived from the request timeout (6 s +
#: 2 s notice = exactly 8 s) left zero margin and the client gave up at the same
#: instant the successor answered. So the hold is the client's budget minus the
#: notice minus :data:`ROLL_HOLD_MARGIN_S` for write-lock queueing and scheduling
#: (2 s), leaving a 4 s hold, pinned by
#: ``test_broker_roll.py::test_hold_plus_notice_fits_the_client_timeout``.
#: It still covers the re-registration path's own worst case: the old broker's
#: ``stop()`` closes session channels after its ≤1 s watcher tick, and the
#: session retries over ≤2 s (``session._REREGISTER_DELAYS_S``) — ~3 s.
ROLL_HOLD_MARGIN_S = 2.0
ROLL_GRACE_S = ROLL_WAIT_S - NOTIFY_ACK_TIMEOUT_S - ROLL_HOLD_MARGIN_S

#: What the ``roll`` audit row says when the old broker's build cannot be read
#: (Q3). Brokers released before the roll existed have no ``version`` in their
#: ``status``; "unknown" read like a fault, while this names the actual cause.
PREDECESSOR_VERSION_UNREPORTED = "version not reported; a broker that predates the roll"

#: A successor that has not been renamed onto the canonical path within this
#: long exits by itself. The roller kills a successor whose hand-off failed, but
#: a roller that itself died mid-roll would otherwise leave an orphan listening
#: on ``broker.next`` forever. Generous against the roller's own 5 s
#: readiness bound so a slow but healthy roll is never cut.
ROLL_HANDOVER_TIMEOUT_S = 30.0

#: How long the successor waits to SEE its predecessor exit before writing the
#: one ``roll`` audit row anyway. The row is written once either way; waiting is
#: only so that, in the normal case, the chain records the roll after the old
#: broker can no longer append rows of its own.
PREDECESSOR_EXIT_WAIT_S = 30.0

#: Capabilities a registrant may declare. ``reroll``: the client re-registers
#: on its own when its channel closes and a DIFFERENT broker answers (see
#: ``session.SessionRegistration``). The roller refuses to roll while any
#: registered session lacks it, because such a session would silently stay
#: unregistered for life and its descendants would hit the unnotified fallback.
KNOWN_CAPS = frozenset({"reroll"})

#: Window over which identical repeated broker denials for the same
#: ``(event, outcome, pid, exe, secret_id)`` are coalesced in memory so a
#: tight polling client cannot bloat ``secrets/store.db`` with millions of
#: duplicate ``deny:key`` / ``deny:retrieve`` rows. The first denial in each
#: window is recorded immediately; suppressed duplicates are summarized on the
#: next window rollover or graceful broker shutdown. Non-denial events are
#: never coalesced.
DENIAL_COALESCE_WINDOW_S = 60.0
_DENIAL_COALESCE_MAX_KEYS = 2048


def _install_version() -> str:
    """This interpreter's installed ``local-operator`` version, or ``""``.

    Reported in ``status`` so a roller can prove its successor runs the SAME
    build it does (security requirement R5) and so the ``roll`` audit row can
    name both versions. Metadata only — never a gate on its own; ``""`` on a
    source checkout with no install metadata.
    """
    try:
        from importlib.metadata import version

        return version("local-operator")
    except Exception:  # noqa: BLE001 - a version string is evidence, not a dependency
        return ""


class BrokerError(SecretStoreError):
    """The broker refused a request, with a reason meant for the operator."""


class _BrokerBindRefused(BrokerError):
    """The kernel denied binding the rendezvous socket."""


@dataclass
class _Session:
    """A registered live lop session and the channel back to it.

    ``identity`` is pinned at registration and never re-resolved: that is what
    makes a dead session's descendants stop being authorized even if the pid
    comes back around on a different process.
    """

    identity: ProcessIdentity
    connection: socket.socket
    session_id: str | None
    #: The unlocked TERMINAL this session's standing rests on, when it had no
    #: standing of its own. ``None`` for a session that registered under the
    #: keyfile tier's ticket-only rule or that descended from another
    #: registered session. A session holding this is revoked when that terminal
    #: dies, which is what keeps the unlock grant bounded by the terminal's
    #: lifetime rather than the broker's (QA Q8).
    granting_terminal: int | None = None
    #: Serialises writes to this session's connection. Two concurrent
    #: retrievals attributed to the same session would otherwise interleave
    #: their notify frames on one stream and each read the other's ack.
    write_lock: threading.Lock = field(default_factory=threading.Lock)
    #: What the registrant declared it can do (:data:`KNOWN_CAPS` only). Reported
    #: in ``status`` so a roller can tell a session that will re-register with a
    #: successor from one that would be stranded by the roll.
    caps: tuple[str, ...] = ()


class SecretBroker:
    """The daemon. Construct, :meth:`start`, and :meth:`stop` when done.

    ``key_provider`` returns the master key and is called lazily so a locked
    passphrase-mode broker can start, listen, and answer ``status`` and
    ``unlock`` without holding a key at all.
    """

    def __init__(
        self,
        base: Path | None = None,
        *,
        key_provider: Callable[[], bytes] | None = None,
        idle_shutdown_s: float = IDLE_SHUTDOWN_S,
        notify_ack_timeout_s: float = NOTIFY_ACK_TIMEOUT_S,
        bind_path: Path | None = None,
        predecessor: ProcessIdentity | None = None,
        expected_sessions: dict[int, ProcessIdentity] | None = None,
        roll_grace_s: float = ROLL_GRACE_S,
        expected_caps: dict[int, tuple[str, ...]] | None = None,
        predecessor_version: str = "",
        roller: ProcessIdentity | None = None,
    ) -> None:
        """``bind_path``/``predecessor``/``expected_sessions`` make a SUCCESSOR.

        A successor binds beside the live broker (``broker.next``) and is
        renamed onto the canonical path by ``secrets.roll.roll_broker``; it learns
        that it was renamed by watching the canonical path's inode, never by a
        message, so the old broker hands it nothing. ``expected_sessions`` is
        METADATA ONLY — pids pinned with their start times (security R2) — and
        is used solely to HOLD, never to grant: see :data:`ROLL_GRACE_S`.
        ``expected_caps`` is what those sessions declared to the predecessor,
        re-reported in ``status`` so a back-to-back roll still sees them (Q1).
        ``predecessor_version`` names the old build in the ``roll`` audit row
        (S3). ``roller`` is the process that spawned this successor; if it dies
        between the rename and its SIGTERM, this broker retires the predecessor
        itself (CR3, see :meth:`_retire_orphaned_predecessor`).
        """
        self._base = base
        #: Where every client connects. A successor binds elsewhere first and
        #: only reaches this path through the roller's atomic rename.
        try:
            self._canonical = socket_path(base)
        except BrokerUnavailable as exc:
            raise _BrokerBindRefused(str(exc)) from exc
        self._path = bind_path if bind_path is not None else self._canonical
        self._predecessor = predecessor
        self._expected: dict[int, ProcessIdentity] = dict(expected_sessions or {})
        self._expected_caps: dict[int, tuple[str, ...]] = dict(expected_caps or {})
        self._predecessor_version = predecessor_version
        self._roller = roller
        self._roll_grace_s = roll_grace_s
        #: Set when the rename onto the canonical path is observed; until then a
        #: hold is bounded per request by ``roll_grace_s`` alone.
        self._grace_deadline: float | None = None
        #: Exactly one ``roll`` audit row per successor (security R6).
        self._roll_audited = False
        self._key_provider = key_provider
        self._idle_shutdown_s = idle_shutdown_s
        self._notify_ack_timeout_s = notify_ack_timeout_s

        self._key: bytes | None = None
        self._server: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        #: The accept-thread survivor episode this broker has already warned
        #: about (Q1/R1-1). Keyed by thread identity, not a bool: a REPLACEMENT
        #: accept thread is a new episode and may warn, while a repeated stop()
        #: of the same live thread stays silent. Dropped with the handle.
        self._accept_thread_warned: threading.Thread | None = None
        self._workers: set[threading.Thread] = set()
        #: Long-lived session watchers, budgeted apart from ``_workers`` (R4).
        #: One per registered session for that session's whole life, so
        #: counting them against the request budget let registrations starve
        #: retrievals; they are bounded by ``MAX_SESSIONS`` instead.
        self._watchers: set[threading.Thread] = set()
        self._stopping = threading.Event()
        #: Set by :meth:`stop` only AFTER in-flight requests drained; it is what
        #: ends session watchers (review CR2). Kept apart from ``_stopping`` so
        #: "accept nothing new" and "drop the sessions" are two ordered steps.
        self._closing_sessions = threading.Event()

        #: Guards ``_sessions``, ``_workers``, ``_watchers`` and the
        #: accept-thread survivor latch only. Never held across I/O.
        self._lock = threading.Lock()
        self._sessions: dict[int, _Session] = {}
        self._last_activity = time.monotonic()
        #: Inode of the socket THIS broker bound, so shutdown never unlinks a
        #: successor's socket at the same path. See :meth:`start`.
        self._bound_inode: int | None = None
        #: Consecutive wrong passphrases, reset by a successful unlock (R6).
        self._unlock_failures = 0
        #: Terminals that proved knowledge of the passphrase by unlocking this
        #: broker, pinned by identity. Authorizing ancestors for this boot in
        #: the hardened tier only — see :meth:`_grant_terminal`.
        self._terminals: dict[int, ProcessIdentity] = {}
        #: In-memory 60 s coalescing windows for identical broker denials:
        #: ``(event, outcome, pid, exe, secret_id) -> (window_start_mono, suppressed_count)``.
        self._denial_lock = threading.Lock()
        self._denial_windows: dict[
            tuple[str, str, int | None, str | None, str | None], tuple[float, int]
        ] = {}

    # --- lifecycle ----------------------------------------------------------

    @property
    def path(self) -> Path:
        """The socket this broker listens on."""
        return self._path

    def start(self) -> None:
        """Bind, secure and begin accepting. Raises :class:`BrokerError`.

        The socket is created inside the 0700 secrets directory and chmod'd
        0600 immediately. Both halves matter and macOS enforces them at
        ``connect()`` (spike 7), so this is a genuine barrier against other
        uids rather than advisory metadata.

        **On a platform with no peer-identity probe this refuses to bind at
        all.** ``_serve_connection`` already fails closed per connection, so
        the observable behaviour there would be identical — but only after an
        operator has started a daemon, watched it listen, and been denied by
        it. A daemon that can serve nobody is a mystery to debug; a refusal
        that names the platform is not. The message names the working
        alternative, because the keyfile tier needs no broker at all.
        """
        if not PEER_AUTHENTICATION_SUPPORTED:
            raise BrokerError(broker_unsupported_reason() or "")
        from local_operator.secrets.keys import ensure_secrets_dir, secrets_dir

        ensure_secrets_dir(self._base)
        # socket_path() already relocates to a short private directory when the
        # natural path would exceed sun_path; that directory has to exist and be
        # ours before anything binds inside it.
        if self._path.parent != secrets_dir(self._base):
            try:
                ensure_runtime_dir(self._path.parent)
            except PermissionError as exc:
                raise _BrokerBindRefused(f"cannot prepare broker directory: {exc}") from exc
        path_bytes = len(os.fsencode(self._path))
        if path_bytes > MAX_SOCKET_PATH:
            # Even the fallback can be too long inside a sandbox with a deep
            # TMPDIR. A different starter cannot make this rendezvous usable.
            error = _BrokerBindRefused if self._path == self._canonical else BrokerError
            raise error(
                f"the broker socket path is {path_bytes} bytes, over the "
                f"{MAX_SOCKET_PATH}-byte limit a unix socket allows: {self._path}"
            )
        try:
            self._reap_stale_socket()
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        except PermissionError as exc:
            raise _BrokerBindRefused(f"cannot prepare broker socket: {exc}") from exc
        try:
            server.bind(str(self._path))
        except OSError as exc:
            server.close()
            if isinstance(exc, PermissionError) or exc.errno in (errno.EACCES, errno.EPERM):
                raise _BrokerBindRefused(
                    f"could not bind the broker socket {self._path}: {exc}"
                ) from exc
            if exc.errno == errno.EADDRINUSE:
                raise BrokerError(f"another broker is already listening on {self._path}") from exc
            raise BrokerError(f"could not bind the broker socket {self._path}: {exc}") from exc
        os.chmod(self._path, 0o600)
        # Remember WHICH inode we bound. `stop()` unlinks by path, and a path
        # is not an identity: a broker that is still draining in-flight
        # requests while its replacement has already bound a fresh socket at
        # the same path would otherwise delete the SUCCESSOR's socket on its
        # way out, leaving a live daemon nothing can connect to. Found by
        # `broker restart` (QA Q4), which makes that overlap routine rather
        # than rare.
        try:
            self._bound_inode = self._path.stat().st_ino
        except OSError:  # pragma: no cover - the bind just succeeded
            self._bound_inode = None
        server.listen(MAX_WORKERS)
        # A timeout on accept() is what lets the accept loop notice _stopping
        # and the idle deadline; a blocking accept would only wake on a
        # connection, so a quiet broker could never shut itself down.
        server.settimeout(0.5)
        self._server = server
        self._stopping.clear()
        self._closing_sessions.clear()
        self._last_activity = time.monotonic()
        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="secret-broker-accept", daemon=True
        )
        self._accept_thread.start()
        if self._predecessor is not None:
            threading.Thread(
                target=self._await_handover, name="secret-broker-handover", daemon=True
            ).start()

    def _await_handover(self) -> None:
        """A successor's half of the roll: notice the rename, start grace, audit once.

        Nothing here talks to the predecessor. The commit point is the roller's
        rename, observed as the canonical path taking this broker's inode; the
        predecessor's exit is observed as its pinned identity disappearing. The
        old broker therefore hands over no secret, key or token (security
        constraint: pids only), and remains authoritative until the rename.

        A successor that is never renamed exits on its own after
        :data:`ROLL_HANDOVER_TIMEOUT_S`, so a roller that died mid-roll cannot
        leave an orphan holding ``broker.next``.
        """
        deadline = time.monotonic() + ROLL_HANDOVER_TIMEOUT_S
        while not self._stopping.is_set() and not self._adopt_canonical_if_renamed():
            if time.monotonic() >= deadline:
                logger.warning("secrets: successor broker was never handed the socket; exiting")
                self._stopping.set()
                return
            self._stopping.wait(0.05)
        if self._stopping.is_set():
            return
        self._grace_deadline = time.monotonic() + self._roll_grace_s
        predecessor = self._predecessor
        assert predecessor is not None
        exit_deadline = time.monotonic() + PREDECESSOR_EXIT_WAIT_S
        retired = False
        while not self._stopping.is_set() and time.monotonic() < exit_deadline:
            current = process_info(predecessor.pid)
            if current is None or not current.same_process_as(predecessor):
                break
            if not retired:
                retired = self._retire_orphaned_predecessor(predecessor)
            self._stopping.wait(0.1)
        self._audit_roll(predecessor.pid)

    def _retire_orphaned_predecessor(self, predecessor: ProcessIdentity) -> bool:
        """SIGTERM the predecessor when the roller died before doing so (review CR3).

        After the rename the predecessor receives no new connections, but it
        keeps its session channels open — and while it does, those sessions see
        no EOF and never re-register here. If the roller (an update child) died
        between the rename and its SIGTERM, nothing else would ever stop it: it
        never idles out while sessions are registered. So the successor does it.

        **Only when the roller is provably gone and never signalled.** The
        roller records ``signalled`` in the roll sentinel BEFORE its own
        SIGTERM; a second SIGTERM would land inside the predecessor's draining
        ``stop()`` as another KeyboardInterrupt and cut its in-flight
        notify/ack (R3), so this never doubles the roller's signal. Returns
        True once the question is settled (signalled by either side), so the
        caller stops asking.

        **Pid-reuse guard.** The predecessor is pinned by start time and must
        still run the broker module, the same two checks the roller makes.
        """
        roller = self._roller
        if roller is None:
            return True
        current_roller = process_info(roller.pid)
        if current_roller is not None and current_roller.same_process_as(roller):
            return False  # the roller is alive and owns the signal
        from local_operator.secrets.roll import (
            roller_signalled,
            verified_broker_process,
        )

        if roller_signalled(self._base, predecessor.pid):
            return True
        if not verified_broker_process(predecessor):
            return True
        try:
            os.kill(predecessor.pid, signal.SIGTERM)
        except OSError:
            return True
        logger.warning(
            "secrets: the broker roll's caller exited before retiring the previous "
            "broker (pid %s); this broker signalled it",
            predecessor.pid,
        )
        return True

    def _audit_roll(self, old_pid: int) -> None:
        """The ONE ``roll`` row a successful roll leaves in the chain (security R6).

        Old and new pid plus this build's version ride in ``outcome``, the same
        free-text slot the revocation rows use; no secret name or value is ever
        part of it. Flag-guarded so a repeated call cannot write a second row.
        A locked passphrase-tier broker has no key and so no chain to append to
        (see :meth:`_audit`); there the update report is the record.
        """
        if self._roll_audited:
            return
        self._roll_audited = True
        me = process_info(os.getpid())
        if me is None:  # pragma: no cover - our own pid is always readable
            return
        version = _install_version() or "unknown"
        # S3: both builds, so the chain alone answers "what did this update move
        # the broker from?" — the old version comes from the predecessor's own
        # pre-gate `status`, read once by `_successor_inputs`.
        old_version = self._predecessor_version or PREDECESSOR_VERSION_UNREPORTED
        self._audit(
            me,
            "roll",
            f"allow:old pid {old_pid} ({old_version}) -> new pid {me.pid} ({version})",
        )

    def _expected_unregistered_ancestor(self, identity: ProcessIdentity) -> int | None:
        """The predecessor's session this caller descends from, if it has not re-registered.

        Walks the caller's ancestry and stops at the FIRST ancestor that is
        either registered here (then the ordinary path decides, nothing to hold)
        or expected from the predecessor. Expected entries are keyed by pid AND
        start time (``ProcessIdentity.same_process_as``, security R2), so a
        recycled pid never matches.
        """
        if not self._expected:
            return None
        from local_operator.secrets.peer import _walk

        with self._lock:
            sessions = {pid: s.identity for pid, s in self._sessions.items()}
            expected = dict(self._expected)
        for ancestor in _walk(identity.pid):
            registered = sessions.get(ancestor.pid)
            if registered is not None and registered.same_process_as(ancestor):
                return None
            pinned = expected.get(ancestor.pid)
            if pinned is not None and pinned.same_process_as(ancestor):
                return ancestor.pid
        return None

    def _hold_for_reregistration(self, identity: ProcessIdentity) -> int | None:
        """HOLD (never grant) a request whose session has not re-registered yet.

        Returns the still-unregistered session's pid when the hold ran out, else
        ``None`` (no hold applied, or the session came back in time and the
        ORDINARY authorization path decides). The successor waits at most
        :data:`ROLL_GRACE_S` past the observed rename, and never longer than that
        from the request's own arrival.
        """
        pending = self._expected_unregistered_ancestor(identity)
        if pending is None:
            return None
        own_deadline = time.monotonic() + self._roll_grace_s
        while not self._stopping.is_set():
            deadline = own_deadline
            if self._grace_deadline is not None:
                deadline = min(deadline, self._grace_deadline)
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
            pending = self._expected_unregistered_ancestor(identity)
            if pending is None:
                return None
        return self._expected_unregistered_ancestor(identity)

    def _reap_stale_socket(self) -> None:
        """Remove a socket file left behind by a broker that died.

        A crashed daemon leaves the inode; ``bind()`` then fails with
        ``EADDRINUSE`` forever and the operator has a store that cannot start.
        Probed by CONNECTING first: if something answers, a live broker owns
        it and this one must not unlink it out from under a running daemon.
        """
        if not self._path.exists():
            return
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(0.5)
        try:
            probe.connect(str(self._path))
        except PermissionError:
            # A denied connect does not establish that this socket is stale.
            raise
        except OSError:
            # Nothing listening (ECONNREFUSED) or unreachable: the file is a
            # corpse and removing it is the only way forward.
            self._path.unlink(missing_ok=True)
        else:
            raise BrokerError(f"another broker is already listening on {self._path}")
        finally:
            probe.close()

    def _adopt_canonical_if_renamed(self) -> bool:
        """Point ``_path`` at the canonical socket once the roller renamed us there.

        A rename keeps the inode, so "the canonical path now has OUR bound
        inode" is exactly "the hand-off committed". Adopting it is what keeps
        :meth:`_unlink_own_socket` correct for a successor: it must remove the
        canonical file on exit, not look for the temp name that no longer exists.
        """
        if self._path == self._canonical or self._bound_inode is None:
            return self._path == self._canonical
        try:
            renamed = os.lstat(self._canonical).st_ino == self._bound_inode
        except OSError:
            return False
        if renamed:
            self._path = self._canonical
        return renamed

    def _unlink_own_socket(self) -> None:
        """Remove the socket file only if it is still the one we bound.

        Compared by inode rather than by path: see :meth:`start`. A successor
        broker that has already rebound the path owns a DIFFERENT inode, and
        removing it would strand a live daemon behind a missing rendezvous
        point.
        """
        # A successor stopped between the rename and its monitor's next tick
        # still owns the canonical file; adopt it first so this removes it.
        self._adopt_canonical_if_renamed()
        if self._bound_inode is not None:
            try:
                if self._path.stat().st_ino != self._bound_inode:
                    return  # a successor owns this path now; leave it alone
            except OSError:
                return  # already gone
        # One unlink, deliberately: the tree guard counts call sites of this
        # shape, and a single reviewable site is easier to keep honest than two.
        self._path.unlink(missing_ok=True)
        self._bound_inode = None

    def stop(self, timeout: float = 5.0) -> None:
        """Stop accepting, let in-flight requests finish, then clean up.

        ``Thread.join(timeout)`` returns nothing either way, so the accept
        thread's outcome is read from ``is_alive()`` after the join instead of
        assumed. A listener still alive at the deadline is named in a warning
        and its handle is KEPT — this path is also reached from
        ``serve_forever`` on the way out, so a wedged thread must not turn a
        shutdown into an exception. A thread that ignores its stop cannot be
        killed from here; keeping the handle makes the condition observable.

        The warning is LATCHED on the thread object (Q1/R1-1): repeated stop()
        calls still join and re-check, because that re-check is what clears the
        handle once the survivor dies, but only the first call names it. The
        latch is dropped with the handle, so a later listener can warn again.
        """
        self._stopping.set()
        server, self._server = self._server, None
        if server is not None:
            try:
                server.close()
            except OSError:  # pragma: no cover - close rarely fails
                pass
        accept_thread = self._accept_thread
        if accept_thread is not None:
            accept_thread.join(timeout=timeout)
            if accept_thread.is_alive():
                # ONE warning PER survivor episode (Q1/R1-1): a repeated stop()
                # must still join and re-check — that re-check is the only path
                # that clears the handle once the survivor finally dies — but it
                # must not re-warn. The latch is the thread object itself, so a
                # replacement listener can warn again.
                with self._lock:
                    already_warned = self._accept_thread_warned is accept_thread
                    if not already_warned:
                        self._accept_thread_warned = accept_thread
                if not already_warned:
                    logger.warning(
                        "secrets: broker accept thread did not stop within the "
                        "%.1fs stop timeout and is still running — it was not "
                        "killed; the broker is stopping and the thread's handle "
                        "is kept so this stays observable",
                        timeout,
                    )
            else:
                self._accept_thread = None
                self._accept_thread_warned = None
        # **Drain in-flight requests BEFORE dropping the session registry
        # (review CR2 / security S4).** The registry used to be cleared first:
        # an authorized `retrieve` that had not yet looked up its session
        # (`_session_for`) then found none, skipped the redaction notice and
        # sent the value — the §6 leak a roll's SIGTERM would hit on every
        # in-flight descendant read. Request workers are joined while the
        # sessions (and their channels, for the notice/ack) still exist; only
        # then are the channels closed, which is also what ends the watchers,
        # so those are joined last. `_handle_retrieve` additionally refuses a
        # sessionless read while stopping, for a worker that outlives its join.
        with self._lock:
            workers = list(self._workers)
        for worker in workers:
            worker.join(timeout=timeout)
        self._closing_sessions.set()
        with self._lock:
            watchers = list(self._watchers)
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            try:
                session.connection.close()
            except OSError:  # pragma: no cover
                pass
        for watcher in watchers:
            watcher.join(timeout=timeout)
        self.flush_coalesced_denials()
        self._unlink_own_socket()
        # Drop the key reference on the way out. Python offers no guarantee the
        # bytes are scrubbed from the heap, so this is hygiene, not erasure,
        # and is not claimed as more than that.
        self._key = None

    def serve_forever(self) -> None:
        """Block until the broker stops (idle timeout, or :meth:`stop`)."""
        while not self._stopping.is_set():
            self._stopping.wait(0.5)
            if self._should_idle_out():
                break
        self.stop()

    def _should_idle_out(self) -> bool:
        if self._idle_shutdown_s <= 0:
            return False
        with self._lock:
            if self._sessions:
                return False
            idle_for = time.monotonic() - self._last_activity
        return idle_for >= self._idle_shutdown_s

    # --- key handling -------------------------------------------------------

    @property
    def locked(self) -> bool:
        """True when the broker holds no usable key (passphrase mode, pre-unlock)."""
        return self._key is None and self._key_provider is None

    def unlock_with_key(self, key: bytes) -> None:
        """Install an unwrapped master key into memory (used by ``unlock``)."""
        self._key = key

    def _master_key(self) -> bytes:
        """The key this store is CURRENTLY sealed under, never a stale cache.

        **The cache is validated against the database on every use, and that is
        the point of this method (sibling of QA Q10).** The broker holds the key
        in memory for a whole boot while ``rotate`` runs in a different process
        and re-seals the store under a new one. Nothing invalidated this copy,
        so after any rotation the broker kept serving the superseded key: the
        blind index is derived from the master key, so every lookup came back
        "No secret named X" \u2014 the store intact and reported empty. Measured
        directly against a live broker, and the CLI only escaped it because
        `access.py` falls back to reading the key file when the broker's answer
        does not work out.

        The check is a fingerprint comparison, not a re-read of the key: the
        fingerprint is a public column of the store readable WITHOUT a key
        (that is why it exists), so this costs one small SQLite read and never
        needs the plaintext key file \u2014 which in the hardened tier does not
        exist. On a mismatch the cached key is dropped and the tier decides
        what happens next: ``keyfile`` re-reads the new key from disk through
        the provider, while a hardened broker has no way to unwrap the new key
        and must say so, because the passphrase is not held here.
        """
        if self._key is not None and not self._key_opens_store(self._key):
            self._key = None
            if self._key_provider is None:
                raise BrokerError(
                    "the secret store's master key was rotated after this broker was "
                    "unlocked, so the key it holds no longer opens the store. Run "
                    "`lop secret unlock` again to unlock it with the new key."
                )
        if self._key is None:
            if self._key_provider is None:
                raise BrokerError(
                    "the secret store is hardened with a passphrase and this broker is "
                    "locked. Run `lop secret unlock` once to unlock it for this boot."
                )
            self._key = self._key_provider()
        return self._key

    def _key_opens_store(self, key: bytes) -> bool:
        """Does ``key`` match the fingerprint the store records for itself?

        ``True`` whenever the question cannot be answered — no store yet, no
        fingerprint row, an unreadable database — for the same "cannot tell, do
        not guess" reason :func:`recorded_key_fingerprint` returns ``None``
        there. Guessing the other way would make the broker refuse to serve a
        perfectly good key because the database was momentarily unreadable.
        """
        from local_operator.secrets.crypto import key_fingerprint
        from local_operator.secrets.store import recorded_key_fingerprint

        try:
            recorded = recorded_key_fingerprint(self._base)
        except OSError:  # pragma: no cover - unreadable dir; cannot tell
            return True
        return recorded is None or recorded == key_fingerprint(key)

    # --- accept / dispatch --------------------------------------------------

    def _accept_loop(self) -> None:
        while not self._stopping.is_set():
            server = self._server
            if server is None:
                return
            try:
                connection, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                # The listening socket was closed under us by stop().
                return
            with self._lock:
                if len(self._workers) >= MAX_WORKERS:
                    over_capacity = True
                else:
                    over_capacity = False
            if over_capacity:
                self._close_quietly(connection)
                continue
            worker = threading.Thread(
                target=self._serve_connection,
                args=(connection,),
                name="secret-broker-conn",
                daemon=True,
            )
            with self._lock:
                self._workers.add(worker)
            worker.start()

    @staticmethod
    def _close_quietly(connection: socket.socket) -> None:
        try:
            connection.close()
        except OSError:  # pragma: no cover
            pass

    def _serve_connection(self, connection: socket.socket) -> None:
        """Authenticate the peer, then serve it until it goes away."""
        keep_open = False
        try:
            connection.settimeout(REQUEST_TIMEOUT_S)
            try:
                identity = peer_identity(connection)
            except PeerAuthenticationUnavailable as exc:
                # Fail CLOSED and say why. A platform where the peer cannot be
                # identified serves nobody rather than serving everybody.
                self._reply_error(connection, "unauthenticated", str(exc))
                return
            keep_open = self._handle_requests(connection, identity)
        except (ProtocolError, OSError, socket.timeout):
            # A peer that hangs up, stalls or sends junk is ordinary. It is not
            # worth a traceback in a daemon with no console.
            pass
        finally:
            if not keep_open:
                self._close_quietly(connection)
            with self._lock:
                self._workers.discard(threading.current_thread())

    def _handle_requests(self, connection: socket.socket, identity: ProcessIdentity) -> bool:
        """Serve one request. Returns True when the connection must stay open.

        A ``register`` request converts this connection into the session's
        long-lived notification channel, which is why the thread hands
        ownership over rather than closing it.
        """
        request = recv_frame(connection)
        with self._lock:
            self._last_activity = time.monotonic()

        version = request.get("version")
        if version != PROTOCOL_VERSION:
            # **The pid rides on the refusal, and it is load-bearing (Q4).**
            # The advice is "restart the broker", and restarting means stopping
            # THIS daemon — but a version-skewed client cannot ask `status` for
            # the pid, because `status` fails this very gate first. Without the
            # pid here the only actionable message the operator can be given is
            # one they cannot act on, so it is answered as part of the refusal.
            self._reply_error(
                connection,
                "version",
                f"this broker speaks protocol {PROTOCOL_VERSION}, the caller speaks "
                # CR4: `restart` is a roll now, and a roll cannot read a
                # broker that speaks another protocol, so it refuses. Stopping
                # is the remedy that works; the next use starts a current one.
                f"{version!r}. Stop it after updating (lop secret broker stop); the next "
                "secret use starts a current broker, and sessions registered with this "
                "one must restart to keep redaction cover",
                pid=os.getpid(),
                protocol=PROTOCOL_VERSION,
            )
            return False

        operation = request.get("op")
        if operation == "register":
            return self._handle_register(connection, identity, request)
        if operation == "ping":
            send_frame(connection, {"ok": True, "pid": os.getpid()})
            return False
        if operation == "status":
            self._handle_status(connection)
            return False
        if operation == "unlock":
            # **Before the ancestry gate, deliberately (QA Q2).** `unlock`
            # presents the passphrase, and the passphrase IS its
            # authentication — a stronger one than ancestry, since it is never
            # on disk in any form while the ticket and the key file are. Behind
            # the gate this verb was unreachable: unlocking required descending
            # from a registered session, and in a freshly-booted hardened store
            # there are no sessions yet, so `harden` bricked the store outright.
            # Ordering it here is what makes the passphrase tier enterable.
            self._handle_unlock(connection, identity, request)
            return False

        # **No ticket shortcut on data operations, in either tier.** A ticket
        # is a FILE, and the detached attacker reads files owned by this uid as
        # easily as the operator does, so accepting one in place of ancestry
        # here would serve exactly the script §8 promises to stop — measured,
        # as a regression, when an earlier revision of this fix did that. The
        # operator's own terminal is served instead by proving knowledge of the
        # passphrase (`_grant_terminal`) in the hardened tier, and by
        # `access.py`'s key-file fallback in the keyfile tier, where §8 already
        # concedes the broker is not the boundary.
        # **A successor holds its predecessor's sessions' descendants (§6).** See
        # ROLL_GRACE_S. If the session never comes back, the answer is the
        # `unredactable` refusal, NOT `unauthorized`: `access.retrieve_secret`
        # turns a denial into an unnotified local decrypt in the keyfile tier,
        # and that is precisely the leak a roll must not create (security R1).
        # `unredactable` reaches the caller as a bare SecretStoreError, which no
        # fallback catches. Only `retrieve` carries a value a session must scrub;
        # `key` is held for the same window and then decided as it always was.
        if operation in ("key", "retrieve"):
            stranded = self._hold_for_reregistration(identity)
            if stranded is not None and operation == "retrieve":
                reason = (
                    f"session {stranded} was registered with the previous secret broker and "
                    "has not re-registered with this one, so this value cannot be kept out "
                    "of its transcript and was not served"
                )
                self._audit_denial(identity, operation, reason)
                self._reply_error(connection, "unredactable", reason)
                return False

        allowed, reason = self._authorize(identity)
        if not allowed:
            self._audit_denial(identity, operation, reason)
            self._reply_error(connection, "unauthorized", reason)
            return False

        if operation == "key":
            self._handle_key(connection, identity)
        elif operation == "retrieve":
            self._handle_retrieve(connection, identity, request)
        else:
            self._reply_error(connection, "protocol", f"unknown operation {operation!r}")
        return False

    def _authorize(self, identity: ProcessIdentity) -> tuple[bool, str]:
        """Ancestry check against the registered sessions."""
        allowed, reason, _ = self._authorize_by(identity)
        return allowed, reason

    def _authorize_by(self, identity: ProcessIdentity) -> tuple[bool, str, int | None]:
        """:meth:`_authorize`, also reporting WHICH entry admitted the caller.

        The registry is COPIED under the lock and the walk runs outside it: the
        walk makes syscalls per hop, and holding the lock across them would let
        one slow walk stall every other session's registration.
        """
        terminals = self._live_terminals()
        with self._lock:
            sessions = {pid: session.identity for pid, session in self._sessions.items()}
            # A terminal that unlocked this broker authorizes its descendants
            # exactly as a registered session does (see `_grant_terminal`).
            # Merged here rather than kept in a second walk so there is ONE
            # authorization path to reason about and audit.
            sessions.update(terminals)
        allowed, reason, by = authorize_by(identity, sessions)
        if not allowed or by is None:
            return allowed, reason, None
        return allowed, reason, self._grant_behind(by, terminals)

    def _grant_behind(self, authorizer: int, terminals: dict[int, ProcessIdentity]) -> int | None:
        """Which granted TERMINAL an authorization ultimately rests on, if any.

        **Standing is inherited, or the bound is one hop deep (QA Q8).** A
        squatter admitted by the unlocked terminal registers as a session; its
        child then registers as a *descendant of that session*, whose authorizer
        is the squatter rather than the terminal. Without this, the child's
        ``granting_terminal`` would be ``None`` and it would survive the sweep
        that removes its parent — the same escape one level down. So a session
        admitted by another session inherits whatever that session's standing
        rested on, and one sweep revokes the whole chain.

        ``None`` means the authorization stands on its own: a session that
        registered under the keyfile tier's ticket-only rule, or one whose chain
        reaches a session with no borrowed standing.
        """
        if authorizer in terminals:
            return authorizer
        with self._lock:
            session = self._sessions.get(authorizer)
        return session.granting_terminal if session is not None else None

    def _live_terminals(self) -> dict[int, ProcessIdentity]:
        """Granted terminals whose process is still the one that unlocked, evicting the rest.

        **Why entries are dropped rather than merely skipped (review R10).** A
        dead grant authorizes nobody either way, but :func:`authorize` STOPS the
        walk on a registered-pid/identity mismatch rather than continuing past
        it. So a stale entry whose pid was recycled onto an unrelated process
        that happens to sit in a legitimate caller's ancestry denies that caller
        with a confusing "pid was reused" message — it fails toward locking the
        operator out of their own credentials. Reaping here also bounds
        ``_terminals``, which was otherwise the one unbounded dict on the
        security path, asymmetric with the ``MAX_SESSIONS`` cap this PR added
        for R4.

        Called on the authorization path rather than on a timer: it is one
        ``process_info`` per grant (typically one), and a grant that just died
        must stop authorizing on the NEXT request, not at the next tick.
        """
        with self._lock:
            snapshot = dict(self._terminals)
        live = {
            pid: identity
            for pid, identity in snapshot.items()
            if (current := process_info(pid)) is not None and identity.same_process_as(current)
        }
        dead = set(snapshot) - set(live)
        if dead:
            with self._lock:
                for pid in dead:
                    # Only if it is still the same grant: an unlock between the
                    # snapshot and here may have re-granted this pid.
                    if self._terminals.get(pid) is snapshot[pid]:
                        del self._terminals[pid]
            # **The grant is bounded by the terminal's LIFETIME, and this is
            # what makes that true (QA Q8).** A process inside a granted
            # terminal may register itself as a session, and a registered
            # session is an independent authorizing entry: killing the terminal
            # left the self-registered squatter serving secrets to its own
            # descendants for the broker's whole life, while a control shell in
            # the same terminal was correctly denied. Measured, not theorised.
            # Standing that was borrowed from a terminal ends with it, so the
            # sessions admitted on that basis are revoked here.
            self._revoke_sessions_granted_by(dead)
        return live

    def _revoke_sessions_granted_by(self, terminals: set[int]) -> None:
        """Deregister sessions whose only standing was a now-dead granted terminal.

        Their channels are closed as well as dropped: closing is what the
        session's own client observes as revocation, and a session left holding
        an open channel it believes is live would keep receiving §6 notify
        frames for retrievals it is no longer entitled to see.
        """
        with self._lock:
            revoked = [
                session
                for session in self._sessions.values()
                if session.granting_terminal in terminals
            ]
            for session in revoked:
                del self._sessions[session.identity.pid]
        for session in revoked:
            self._audit(
                session.identity,
                "register",
                f"revoked:the terminal that authorized this session ({session.granting_terminal}) "
                "has exited",
            )
            self._close_quietly(session.connection)

    # --- operations ---------------------------------------------------------

    def _handle_register(
        self, connection: socket.socket, identity: ProcessIdentity, request: dict[str, Any]
    ) -> bool:
        """Register the CONNECTING process as a live session, if entitled.

        A session may only register ITSELF. The pid is taken from the kernel's
        view of the connection, never from the request body — a self-declared
        pid would let any process register an arbitrary victim pid and then
        authorize its own descendants through it.

        **Entitlement is a ticket, because no process-shape check is sound
        (review R1).** Registration used to be unauthenticated, and since
        :func:`~local_operator.secrets.peer._walk` yielded the peer as the first
        element of its own ancestry, any process that registered itself became
        its own authorizing ancestor — one frame from a detached script to the
        master key. The repair cannot be "check that the peer looks like a
        session": measured here, a same-uid attacker forges ppid 1, session
        leadership and even a controlling tty (``pty.fork``), and code
        signatures are unreadable (§2.1). So the registrant presents a secret
        from the 0700 secrets directory instead — see
        :func:`~local_operator.secrets.keys.registration_ticket` for why that is
        honest per tier rather than circular.

        Compared in constant time: the ticket is a fixed-length secret and a
        length-independent early-exit comparison would leak its bytes to a peer
        allowed to retry.
        """
        if not self._ticket_is_valid(request.get("ticket")):
            reason = "the caller did not present a valid session registration ticket"
            self._audit_denial(identity, "register", reason)
            self._reply_error(connection, "unauthorized", reason)
            return False
        # **In the hardened tier the ticket alone is not enough, and this is
        # the finding my own adversarial test caught.** A detached `setsid`
        # attacker reads the 0600 ticket exactly as it reads any file owned by
        # this uid, so a ticket-only gate let it register itself against an
        # UNLOCKED passphrase-tier broker and retrieve the canary — R1
        # reopened by a different door. Nothing on disk can separate that
        # attacker from the operator, so in this tier a registrant must also
        # descend from something that proved knowledge of the passphrase: a
        # granted terminal (`_grant_terminal`) or an already-registered
        # session. `keyfile` mode keeps the ticket-only path, where §8 already
        # concedes that a caller able to read the ticket could read the master
        # key beside it.
        granting_terminal: int | None = None
        if not self._is_keyfile_tier():
            allowed, why, granting_terminal = self._authorize_by(identity)
            if not allowed:
                reason = (
                    "this store is hardened, so registering a session also requires descending "
                    f"from an unlocked terminal or a registered session ({why})"
                )
                self._audit_denial(identity, "register", reason)
                self._reply_error(connection, "unauthorized", reason)
                return False

        session = _Session(
            identity=identity,
            connection=connection,
            session_id=str(request.get("session_id") or "") or None,
            # Recorded so this session dies with the terminal it borrowed its
            # standing from (QA Q8). `None` when the session had standing of
            # its own — it descended from another registered session, or the
            # keyfile tier admitted it on the ticket alone — in which case no
            # terminal's death should revoke it.
            granting_terminal=granting_terminal,
            caps=_declared_caps(request.get("caps")),
        )
        # Reserve the channel's first frame BEFORE publishing it: a descendant
        # can find the session as soon as it enters _sessions, and its notifier
        # uses this same lock. Locking only send_frame leaves that earlier race
        # open. Take the session lock outside _lock, and release _lock before
        # audit/socket work; never wait on a published session's writer while
        # holding the broker lock (the watcher also needs the broker lock).
        with session.write_lock:
            with self._lock:
                previous = self._sessions.get(identity.pid)
                # Re-registration by the same pid replaces rather than adds, so a
                # session that reconnects cannot consume a second slot.
                if previous is None and len(self._sessions) >= MAX_SESSIONS:
                    over_capacity = True
                else:
                    over_capacity = False
                    self._sessions[identity.pid] = session
                    self._last_activity = time.monotonic()
            if over_capacity:
                # R4: registrations used to be free AND unbounded, so 64 of them
                # exhausted the worker budget and wedged the broker for every
                # legitimate caller — a denial of the operator's whole credential
                # set. Refuse loudly and audit it instead of closing the connection
                # silently, so the cause is in the chain rather than invisible.
                reason = f"the broker already holds {MAX_SESSIONS} registered sessions"
                self._audit_denial(identity, "register", reason)
                self._reply_error(connection, "unavailable", reason)
                return False
            if previous is not None:
                self._close_quietly(previous.connection)
            self._audit(identity, "register", "allow")
            # `pid` lets the client tell, when this channel later closes, whether a
            # DIFFERENT broker took over (re-register) or this one revoked it (do
            # not fight a revocation). Extra fields are ignored by older clients.
            send_frame(connection, {"ok": True, "registered": identity.pid, "pid": os.getpid()})

        watcher = threading.Thread(
            target=self._watch_session,
            args=(session,),
            name=f"secret-broker-session-{identity.pid}",
            daemon=True,
        )
        with self._lock:
            self._watchers.add(watcher)
        watcher.start()
        return True

    def _watch_session(self, session: _Session) -> None:
        """Deregister a session when its process dies or its socket closes.

        Two independent signals, because either alone has a hole: the socket
        closing covers a clean exit, and the liveness poll covers a session
        killed with SIGKILL whose socket lingers in the kernel. A session that
        is gone MUST stop authorizing its descendants promptly, which is the
        property §2.1 rests on.

        There is a THIRD way this loop ends and it is not an error: the broker
        itself may close the channel out from under the watcher when a grant is
        revoked (:meth:`_revoke_sessions_granted_by`). Every operation on the
        connection is therefore inside the `try`, including the `settimeout`
        that used to sit above it — a revocation racing this loop otherwise
        raised `EBADF` on a daemon thread, which surfaces as an unhandled
        thread exception rather than the orderly teardown it actually is.
        """
        try:
            # `_closing_sessions`, not `_stopping` (review CR2): watchers must
            # outlive the request drain in `stop()`, or the one that wakes first
            # deregisters its session while an authorized retrieve is still
            # in flight, and that retrieve serves the value with no notice.
            while not self._closing_sessions.is_set():
                current = process_info(session.identity.pid)
                if current is None or not current.same_process_as(session.identity):
                    break
                try:
                    session.connection.settimeout(1.0)
                    # The session sends nothing on this channel except acks,
                    # which _notify_session consumes under the write lock. A
                    # read here that returns b"" means the far end closed.
                    with session.write_lock:
                        session.connection.setblocking(False)
                        try:
                            if session.connection.recv(1, socket.MSG_PEEK) == b"":
                                break
                        except BlockingIOError:
                            pass
                        except OSError:
                            break
                        finally:
                            # Restoring blocking mode is best-effort for the
                            # same reason: a revoked channel is already closed
                            # and the restore is meaningless, not a failure.
                            with suppress(OSError):
                                session.connection.setblocking(True)
                except OSError:
                    break
                self._closing_sessions.wait(1.0)
        finally:
            with self._lock:
                if self._sessions.get(session.identity.pid) is session:
                    del self._sessions[session.identity.pid]
            self._close_quietly(session.connection)
            with self._lock:
                self._watchers.discard(threading.current_thread())

    def _handle_status(self, connection: socket.socket) -> None:
        """Pre-gate metadata: who is registered, and which build is answering.

        ``session_lineage`` (pid, start time, declared caps) is the ONLY thing a
        successor or roller learns about sessions from this broker — metadata,
        never a value, key or ticket (security R2). ``version`` and ``prefix``
        let a roller prove its successor runs its own install (security R5).
        All are extra fields, so an older client reading ``status`` is unaffected.
        """
        import sys as _sys

        with self._lock:
            sessions = sorted(self._sessions)
            lineage = [
                {
                    "pid": pid,
                    "start_time": self._sessions[pid].identity.start_time,
                    "caps": list(self._sessions[pid].caps),
                }
                for pid in sessions
            ]
            expected = {
                pid: identity
                for pid, identity in self._expected.items()
                if pid not in self._sessions
            }
        # **Held sessions are reported too (QA Q1).** A session the predecessor
        # had, which has not re-registered here yet, is invisible in
        # `sessions`; a SECOND roll right behind the first then gave its own
        # successor an expected set without it, and that session's descendants
        # met a broker that neither knew nor held them — the unnotified
        # fallback. Only live ones (same pid AND start time) are listed, and
        # `settling` says whether this broker is still inside its hold window,
        # which is when the roller defers rather than stacking a second roll.
        expected_lineage = []
        for pid, identity in sorted(expected.items()):
            current = process_info(pid)
            if current is None or not current.same_process_as(identity):
                continue
            expected_lineage.append(
                {
                    "pid": pid,
                    "start_time": identity.start_time,
                    "caps": list(self._expected_caps.get(pid, ())),
                }
            )
        grace = self._grace_deadline
        settling = bool(self._expected) and (grace is None or time.monotonic() < grace)
        send_frame(
            connection,
            {
                "ok": True,
                "pid": os.getpid(),
                "locked": self._key is None and self._key_provider is None,
                "sessions": sessions,
                "protocol": PROTOCOL_VERSION,
                "session_lineage": lineage,
                "expected_lineage": expected_lineage,
                "settling": settling,
                "version": _install_version(),
                "prefix": _sys.prefix,
            },
        )

    def _handle_key(self, connection: socket.socket, identity: ProcessIdentity) -> None:
        """Serve the master key to an authorized peer.

        This is the seam :mod:`local_operator.secrets.access` documents: the
        peer then talks to SQLite directly, so the database's concurrency story
        stays in WAL (§4, measured at 10 concurrent readers) instead of being
        re-implemented inside a single daemon.

        It also means an authorized peer holds the key, which is stated plainly
        rather than hidden: authorization is ancestry, so anything a lop session
        can spawn can obtain the key. The broker's boundary is against
        processes OUTSIDE that lineage, not within it (§9.1).
        """
        try:
            key = self._master_key()
        except BrokerError as exc:
            self._reply_error(connection, "locked", str(exc))
            return
        self._audit(identity, "key", "allow")
        send_frame(connection, {"ok": True, "key": encode_bytes(key)})

    def _ticket_is_valid(self, offered: Any) -> bool:
        """Does ``offered`` match this store's registration ticket?

        Compared with :func:`hmac.compare_digest` so a peer that may retry
        cannot walk the ticket out byte by byte off the timing of an early
        exit. A missing or unreadable ticket file denies rather than opening
        registration: failing closed is the only safe direction for the verb
        that grants standing to ask for the key.
        """
        from local_operator.secrets.keys import registration_ticket

        if not isinstance(offered, str) or not offered:
            return False
        try:
            expected = registration_ticket(self._base)
            candidate = decode_bytes(offered)
        except (SecretStoreError, OSError, ValueError):
            return False
        return hmac.compare_digest(candidate, expected)

    def _is_keyfile_tier(self) -> bool:
        """May a registrant be admitted on the ticket alone, with no lineage?

        The tier decides how much a ticket is worth. In ``keyfile`` mode the
        ticket sits beside ``master.key``, so a caller able to read one could
        read the other and decrypt the store with no broker at all — §8 records
        that this tier stops nobody at the socket. In ``passphrase`` mode the
        only unwrapped copy is in this process's memory, so a file secret
        proves nothing and lineage from the passphrase is required instead.

        **Asks :func:`~local_operator.secrets.keys.key_of_record_is_plaintext`,
        NOT :func:`~local_operator.secrets.keys.key_mode` (review R4-1).** This
        is an authorization decision, and `key_mode` answers on the mere
        presence of `master.key` — a path any process running as this uid can
        create. Consuming the display predicate here meant an attacker could
        write 32 random bytes to it, flip this gate to the ticket-only path,
        register, and be served the unwrapped master key out of this process's
        memory; measured 3/3 from a detached `setsid` process at ppid=1 against
        a genuinely hardened, unlocked store. The planted key was junk, so it
        was never key theft — it was a lie told to a predicate that only
        observed. The validating predicate checks the installed key against the
        fingerprint the database records, which an attacker cannot forge
        without the key it names.

        Fails closed (treats the store as hardened) if the answer cannot be
        established, because the hardened path is the one with the stricter
        check and a wrong denial in the keyfile tier is absorbed by
        `access.py`'s documented key-file fallback.
        """
        from local_operator.secrets.keys import key_of_record_is_plaintext

        try:
            return key_of_record_is_plaintext(self._base)
        except OSError:  # pragma: no cover - unreadable dir fails closed
            return False

    def _handle_unlock(
        self, connection: socket.socket, identity: ProcessIdentity, request: dict[str, Any]
    ) -> None:
        """Unwrap the passphrase-wrapped key and cache it for this boot.

        Reached BEFORE the ancestry gate (see :meth:`_dispatch`), so the
        passphrase is doing the authenticating here. Every attempt is audited
        and a wrong one costs an increasing delay: without that this is an
        online guessing oracle bounded only by scrypt's ~180 ms (review R6).
        The backoff is applied before the reply rather than by refusing, so a
        legitimate operator who mistypes is slowed rather than locked out of
        their own store — the failure mode that matters when the alternative is
        an unreachable credential set.
        """
        # The recovery-aware variant: it unwraps the key of record and, when
        # that key no longer opens the store, finishes a rotation of a hardened
        # store that was interrupted between its COMMIT and its install. This
        # is the only moment the passphrase exists, so it is the only place a
        # STAGED WRAPPED key can be tested — the keyfile tier's equivalent
        # repair runs unattended in `resolve_master_key`, which can fingerprint
        # plaintext staged keys without one.
        from local_operator.secrets.keys import unwrap_master_key_matching

        passphrase = request.get("passphrase")
        if not isinstance(passphrase, str) or not passphrase:
            self._reply_error(connection, "protocol", "unlock requires a passphrase")
            return
        with self._lock:
            failures = self._unlock_failures
        if failures:
            # Geometric, capped: 0.25s, 0.5s … 8s. Enough to make sustained
            # guessing pointless against scrypt's cost, short enough that a
            # human retry never looks hung.
            time.sleep(min(UNLOCK_BACKOFF_BASE_S * (2 ** (failures - 1)), UNLOCK_BACKOFF_MAX_S))
        try:
            key = unwrap_master_key_matching(self._base, passphrase)
        except SecretStoreError as exc:
            with self._lock:
                self._unlock_failures += 1
            self._audit_denial(identity, "unlock", "wrong passphrase")
            self._reply_error(connection, "passphrase", str(exc))
            return
        self._key = key
        with self._lock:
            self._unlock_failures = 0
        self._grant_terminal(identity)
        self._audit(identity, "unlock", "allow")
        send_frame(connection, {"ok": True})

    def _grant_terminal(self, identity: ProcessIdentity) -> None:
        """Let the terminal that just unlocked keep using the store this boot.

        **The problem this solves, and why nothing simpler works.** In
        ``passphrase`` mode the operator's own ``lop secret get`` is denied by
        construction (§13): typed at a shell prompt it has no lop session among
        its ancestors. Every disk-based credential fails to fix this, because
        the detached `setsid` attacker runs as the same uid and reads any file
        the operator can — measured: honouring the registration ticket here
        served that attacker the unwrapped key, which is R1 all over again.

        So the grant is seeded by the ONE secret that is never on disk in any
        form: the passphrase the operator just typed. Whoever proved knowledge
        of it gets their PARENT — the shell they typed it into — recorded as an
        authorizing ancestor for this boot, exactly like a registered session.
        A later ``lop secret get`` in that same terminal descends from that
        shell and is served; the detached attacker, reparented to launchd, does
        not descend from it and stays denied.

        The residual risk is stated rather than hidden: anything the operator
        subsequently runs *inside that terminal* can read secrets while the
        broker is unlocked. That is §9.1's acknowledged limit ("a script that
        runs `lop` itself") and §9.4's unlock window, not a new hole — and it
        is strictly narrower than the ancestry-free access this replaces.

        Pinned by identity like every other entry, so a shell that exits and
        whose pid is recycled authorizes nothing.
        """
        parent = parent_pid(identity.pid)
        if parent is None or parent <= 0:
            return
        terminal = process_info(parent)
        if terminal is None:
            return
        with self._lock:
            self._terminals[terminal.pid] = terminal

    def _handle_retrieve(
        self, connection: socket.socket, identity: ProcessIdentity, request: dict[str, Any]
    ) -> None:
        """Decrypt one secret and return it — AFTER the owning session acks.

        **This ordering is the §6 invariant and the reason retrieval goes
        through the broker at all.** A value fetched as ``$(lop secret get X)``
        never passes through the session process, so the session's output
        filters have nothing to match on and the secret would appear in the
        transcript verbatim. The broker closes that: it notifies the session
        that owns this peer and WAITS FOR THE ACK before replying to the child.
        Because the child cannot print a value it has not received, and it
        cannot receive one before the session has confirmed it is scrubbing,
        the registration strictly precedes any possible output.

        **It is an invariant because it fails closed (review R3).** It used to
        serve the value anyway after a 2 s timeout, which made the word
        "guarantee" false: a session that never acked — including one an
        attacker kept from acking — leaked the value into the transcript it was
        meant to be scrubbed from. A descendant that cannot be covered by the
        filter is now DENIED rather than served, because the whole reason this
        path exists is that nothing downstream can catch the value afterwards.
        The cost is bounded and honest: the caller gets a clear error naming the
        wedged session, not a hang.

        **The session retrieving for ITSELF is not subject to this and must not
        be.** That is §6 case (1), where the value is returned into the
        session's own process and it registers the redaction directly — there
        is nothing to notify, and demanding an ack from the very process
        blocked on this reply would deadlock the operator's terminal for a
        notice it does not need.
        """
        name = request.get("name")
        if not isinstance(name, str) or not name:
            self._reply_error(connection, "protocol", "retrieve requires a name")
            return
        try:
            key = self._master_key()
        except BrokerError as exc:
            self._reply_error(connection, "locked", str(exc))
            return

        # The role arrives over the wire and defaults to the RESTRICTIVE side, so
        # a client that omits it gets the namespace check rather than an
        # unguarded read. The broker holds the key, so the check has to live
        # here as well as in the store — a guard only in the client would be
        # decoration for anything that spoke this protocol directly.
        # Imported here, beside `SecretStore`, for the reason that import is
        # function-local: reaching for the store's crypto stack must stay a cost
        # the broker pays when it decrypts, not one it pays at import.
        from local_operator.secrets.store import ROLES, SecretStore

        role = request.get("role")
        if role not in ROLES:
            role = "agent"
        session = self._session_for(identity)
        if session is None and self._stopping.is_set():
            # CR2 belt: a worker that outlived `stop()`'s drain may find the
            # registry already cleared. It cannot tell "no session" from "the
            # session was just dropped", so it refuses as `unredactable`, which
            # no fallback catches, rather than serve a value no one will scrub.
            reason = "the secret broker is shutting down and can no longer notify the session"
            self._audit_denial(identity, "retrieve", reason)
            self._reply_error(connection, "unredactable", reason)
            return
        try:
            value = SecretStore(key, base=self._base).get(
                name, role=role, session_id=session.session_id if session else None
            )
        except SecretStoreError as exc:
            # **The class name rides along (R11/Q5).** `"store"` alone erased
            # the difference between "no such secret" and "this record is
            # corrupt", and a caller that must distinguish them — the eval
            # `Mapping`, which owes a `KeyError` for a miss — could not. The
            # code stays for wire compatibility; `kind` is what carries the
            # taxonomy across the seam.
            self._reply_error(connection, "store", str(exc), kind=type(exc).__name__)
            return

        # Notify BEFORE replying, and fail closed when the notice is not
        # acknowledged (R3). `is_self` is the session asking for its own value:
        # §6 case (1), which needs no notice and cannot ack itself.
        is_self = session is not None and session.identity.same_process_as(identity)
        if session is not None and not is_self:
            if not self._notify_session(session, name=name, value=value):
                reason = (
                    f"session {session.identity.pid} did not acknowledge the redaction notice "
                    f"within {self._notify_ack_timeout_s:g}s, so this value cannot be kept out "
                    "of its transcript and was not served"
                )
                self._audit_denial(identity, "retrieve", reason)
                self._reply_error(connection, "unredactable", reason)
                return
        send_frame(connection, {"ok": True, "value": encode_bytes(value)})

    def _session_for(self, identity: ProcessIdentity) -> _Session | None:
        """The registered session this peer descends from, if any."""
        from local_operator.secrets.peer import _walk

        with self._lock:
            sessions = dict(self._sessions)
        for ancestor in _walk(identity.pid):
            session = sessions.get(ancestor.pid)
            if session is not None and session.identity.same_process_as(ancestor):
                return session
        return None

    def _notify_session(self, session: _Session, *, name: str, value: bytes) -> bool:
        """Tell the session to redact ``value``, and wait for its ack.

        Bounded by :data:`NOTIFY_ACK_TIMEOUT_S`. Returns whether the session
        acknowledged; the caller DENIES the retrieval when it did not (R3).

        **Why failing closed is right here, having previously served anyway.**
        The earlier reasoning was that denying turns a cosmetic risk into a
        functional failure. It does not hold: §6 exists precisely because a
        value taken through ``$( )`` is invisible to every filter downstream,
        so an unacknowledged notice does not mean "the transcript is slightly
        at risk", it means this secret WILL be written to the operator's
        transcript in plaintext with nothing left to catch it. That is not
        cosmetic, and an attacker who controls whether the session acks could
        choose it deliberately. A denial, by contrast, is visible and
        recoverable: the caller gets an error naming the wedged session.

        The blast radius is deliberately narrow. Only a descendant retrieval
        can be denied this way — a session fetching its own value never reaches
        here (see :meth:`_handle_retrieve`), so a wedged UI cannot lock the
        operator out of their own store, and ``lop secret get`` typed in a
        terminal with no session ancestor has no notice to wait for.

        The per-session write lock serialises concurrent retrievals attributed
        to the same session, so two notifications cannot interleave on one
        stream and read each other's acks. It is held across a BOUNDED socket
        operation only — never across the ancestry walk or the store read.
        """
        try:
            with session.write_lock:
                session.connection.settimeout(self._notify_ack_timeout_s)
                send_frame(
                    session.connection,
                    {
                        "event": "retrieved",
                        "name": name,
                        "value": encode_bytes(value),
                    },
                )
                reply = recv_frame(session.connection)
            return bool(reply.get("ack"))
        except (OSError, ProtocolError, socket.timeout):
            return False

    # --- audit --------------------------------------------------------------

    @staticmethod
    def _is_denial_audit(event: str, outcome: str) -> bool:
        return outcome.startswith("deny") or event.startswith("deny:")

    def _coalesce_denial(
        self,
        event: str,
        outcome: str,
        pid: int | None,
        exe: str | None,
        secret_id: str | None,
        *,
        now_mono: float | None = None,
    ) -> tuple[bool, str]:
        """Coalesce identical denials within :data:`DENIAL_COALESCE_WINDOW_S`.

        Returns ``(should_write, effective_outcome)``. Non-denial events always
        write immediately unchanged. The first denial for a key writes
        immediately; repeats within 60 s are counted in memory; the next denial
        after the window expires emits a summary suffix ``(+N coalesced)``.
        """
        if not self._is_denial_audit(event, outcome):
            return True, outcome
        moment = time.monotonic() if now_mono is None else now_mono
        key = (event, outcome, pid, exe, secret_id)
        with self._denial_lock:
            existing = self._denial_windows.get(key)
            if existing is None:
                if len(self._denial_windows) >= _DENIAL_COALESCE_MAX_KEYS:
                    expired = [
                        k
                        for k, (started, _) in self._denial_windows.items()
                        if moment - started >= DENIAL_COALESCE_WINDOW_S
                    ]
                    for k in expired:
                        self._denial_windows.pop(k, None)
                    while len(self._denial_windows) >= _DENIAL_COALESCE_MAX_KEYS:
                        oldest_key = min(
                            self._denial_windows, key=lambda k: self._denial_windows[k][0]
                        )
                        self._denial_windows.pop(oldest_key, None)
                self._denial_windows[key] = (moment, 0)
                return True, outcome
            started, suppressed = existing
            if moment - started < DENIAL_COALESCE_WINDOW_S:
                self._denial_windows[key] = (started, suppressed + 1)
                return False, outcome
            self._denial_windows[key] = (moment, 0)
            if suppressed > 0:
                return True, f"{outcome} (+{suppressed} coalesced)"
            return True, outcome

    def flush_coalesced_denials(self) -> int:
        """Emit summary rows for any suppressed denials still held in memory."""
        with self._denial_lock:
            pending = [
                (key, suppressed)
                for key, (_, suppressed) in self._denial_windows.items()
                if suppressed > 0
            ]
            self._denial_windows.clear()
        if not pending:
            return 0
        flushed = 0
        try:
            from local_operator.secrets.store import SecretStore

            key_bytes = self._master_key()
            store = SecretStore(key_bytes, base=self._base)
            for (event, outcome, pid, exe, secret_id), suppressed in pending:
                store.record_broker_event(
                    event=event,
                    outcome=f"{outcome} (+{suppressed} coalesced)",
                    pid=pid,
                    exe=exe,
                    secret_id=secret_id,
                )
                flushed += 1
        except Exception:  # noqa: BLE001 - best-effort shutdown flush
            pass
        return flushed

    def _audit(
        self,
        identity: ProcessIdentity,
        event: str,
        outcome: str,
        *,
        secret_id: str | None = None,
    ) -> None:
        """Record a broker decision against the store's hash chain (§12).

        Best-effort by construction: a store that cannot be opened (locked,
        not yet created, unreadable) must not turn an authorization decision
        into an exception. The decision has already been made by the time this
        runs; losing its audit row is a lesser failure than failing the call.
        """
        try:
            from local_operator.secrets.store import SecretStore

            exe = executable_path(identity.pid)
            should_write, effective_outcome = self._coalesce_denial(
                event, outcome, identity.pid, exe, secret_id
            )
            if not should_write:
                return

            # Resolve through `_master_key`, not `self._key`. In `keyfile` mode
            # the key arrives lazily from `_key_provider` and `self._key` stays
            # None until something forces it, so a bare None check silently
            # dropped EVERY audit row in the default tier — including the
            # `register` rows R5 asks for. A locked passphrase-tier broker
            # genuinely has no key and still returns early, which is correct:
            # there is no chain to append to until it is unlocked.
            key = self._master_key()
            SecretStore(key, base=self._base).record_broker_event(
                event=event,
                outcome=effective_outcome,
                pid=identity.pid,
                exe=exe,
                secret_id=secret_id,
            )
        except Exception:  # noqa: BLE001 - audit must never break a decision
            pass

    def _audit_denial(self, identity: ProcessIdentity, operation: Any, reason: str) -> None:
        self._audit(identity, f"deny:{operation}", "deny")

    def _reply_error(
        self, connection: socket.socket, code: str, message: str, **extra: Any
    ) -> None:
        """Refuse one request. ``extra`` carries fields a caller must act on.

        Kept open-ended rather than growing a parameter per code: the two live
        uses (``kind`` on a store failure, ``pid``/``protocol`` on a version
        refusal) are both "the caller cannot recover without this", and a
        reader unaware of a field ignores it, so adding one is backward
        compatible on the wire.
        """
        try:
            send_frame(connection, {"ok": False, "code": code, "error": message, **extra})
        except (OSError, ProtocolError):  # pragma: no cover - peer already gone
            pass


def _declared_caps(raw: Any) -> tuple[str, ...]:
    """The registrant's declared capabilities, filtered to :data:`KNOWN_CAPS`.

    Bounded and filtered because it arrives over the wire: an unknown or junk
    entry is dropped rather than stored and echoed back through ``status``.
    """
    if not isinstance(raw, list):
        return ()
    return tuple(sorted({cap for cap in raw[:8] if isinstance(cap, str) and cap in KNOWN_CAPS}))


def executable_path(pid: int) -> str | None:
    """The peer's executable path, for the audit trail (§12).

    ``proc_pidpath`` on macOS (spike 1) and ``/proc/<pid>/exe`` on Linux. Best
    effort: it is evidence for the operator reading an audit log, never an
    authorization input — the path is a property of a pid that may already have
    changed, and §2.1 records that verifying the peer's code is not available
    on this platform at all.
    """
    import sys as _sys

    if _sys.platform == "darwin":
        import ctypes

        from local_operator.secrets.peer import _libc

        libc = _libc()
        if libc is None or not hasattr(libc, "proc_pidpath"):
            return None
        buffer = ctypes.create_string_buffer(4096)
        written = libc.proc_pidpath(ctypes.c_int(pid), buffer, ctypes.c_uint32(4096))
        if written <= 0:
            return None
        return buffer.value.decode("utf-8", "replace")
    if _sys.platform.startswith("linux"):
        try:
            return os.readlink(f"/proc/{pid}/exe")
        except OSError:
            return None
    return None


@dataclass(frozen=True)
class _SuccessorInputs:
    """What a successor learns about the broker it replaces: metadata only (R2)."""

    predecessor: ProcessIdentity
    expected: dict[int, ProcessIdentity]
    caps: dict[int, tuple[str, ...]]
    version: str


def _successor_inputs(base: Path | None, predecessor_pid: int) -> _SuccessorInputs | None:
    """What a successor learns about the broker it replaces: identities, nothing else.

    Read from the predecessor's pre-gate ``status`` on the canonical path:
    session pids and their start times (security R2). Each expected session is
    re-pinned HERE from this process's own reading of the kernel and kept only
    when its start time matches the predecessor's report, so a pid recycled
    between the two readings is never held for. ``None`` when the canonical
    path is not answered by the named predecessor — the roll aborts rather
    than guessing which broker it is replacing.

    **The predecessor's OWN held sessions count too (QA Q1).** A predecessor
    that is itself a fresh successor reports, in ``expected_lineage``, the
    sessions it is still holding for; they are merged here so a roll stacked
    behind another keeps holding them instead of dropping them. The roller
    also re-reads the predecessor right before the rename and aborts if a
    session registered after this one-time snapshot (security S1).
    """
    from local_operator.secrets import client

    try:
        status = client.request("status", base)
    except SecretStoreError:
        return None
    if status.get("pid") != predecessor_pid:
        return None
    predecessor = process_info(predecessor_pid)
    if predecessor is None:
        return None
    reported: dict[int, tuple[Any, tuple[str, ...]]] = {}
    lineage = status.get("session_lineage")
    if isinstance(lineage, list):
        for source in (lineage, status.get("expected_lineage") or []):
            if not isinstance(source, list):
                continue
            for entry in source:
                if isinstance(entry, dict) and isinstance(entry.get("pid"), int):
                    reported.setdefault(
                        entry["pid"], (entry.get("start_time"), _declared_caps(entry.get("caps")))
                    )
    else:
        # A predecessor too old to report start times: pin what the kernel says
        # now. The window between its registration and this read is the same
        # one every ancestry check already lives with.
        for pid in status.get("sessions") or ():
            if isinstance(pid, int):
                reported[pid] = (None, ())
    expected: dict[int, ProcessIdentity] = {}
    caps: dict[int, tuple[str, ...]] = {}
    for pid, (start_time, declared) in reported.items():
        identity = process_info(pid)
        if identity is None:
            continue
        if start_time is not None and identity.start_time != start_time:
            continue
        expected[pid] = identity
        caps[pid] = declared
    version = status.get("version")
    if not isinstance(version, str) or not version:
        version = _predecessor_build_version(predecessor_pid)
    return _SuccessorInputs(predecessor, expected, caps, version)


def _predecessor_build_version(pid: int) -> str:
    """The old broker's build read off its own image, for a broker too old to report it (Q3).

    ``status`` only grew a ``version`` field with the roll itself, so the FIRST
    roll after this ships always starts from a broker that cannot name its
    build, and the audit row read "(unknown)" for exactly the roll an operator
    most wants to read. :func:`local_operator.update.version_of_process` reads
    the running process's own argv/image (a generation or an installed tree),
    which is the same observation the update path trusts. Best effort: ``""``
    on any failure, which :meth:`SecretBroker._audit_roll` renders as "not
    reported" rather than guessing.
    """
    try:
        from local_operator.update import version_of_process

        return version_of_process(pid) or ""
    except Exception:  # noqa: BLE001 — a label for an audit row must never abort a roll
        logger.debug("could not read the predecessor broker's version", exc_info=True)
        return ""


def run_broker(
    base: Path | None = None,
    *,
    idle_shutdown_s: float = IDLE_SHUTDOWN_S,
    bind_path: Path | None = None,
    predecessor_pid: int | None = None,
) -> int:
    """Run a broker in the foreground until it stops. The daemon entry point.

    In ``keyfile`` mode the key is read eagerly through a provider so the first
    request does not pay for it; in ``passphrase`` mode there is no provider
    and the broker starts LOCKED, which is what lets ``lop secret unlock``
    reach a listening daemon.
    """
    from local_operator.secrets.keys import key_mode, load_master_key

    # **`key_mode` and not `key_of_record_is_plaintext`, checked deliberately
    # during the R4-1 caller audit.** This is a startup/availability question —
    # "is there a key I can load eagerly, or must I start locked and wait for
    # `unlock`" — not an authorization one, and it is answered in the daemon's
    # own process about its own store. A planted `master.key` does make a
    # hardened broker start with a provider holding junk, but nothing is
    # disclosed by it: the registration gate below validates against the store's
    # fingerprint and still demands lineage, so the junk is never served, while
    # legitimate callers get the honest "sealed under a key that is not on disk"
    # and `status` names the planted file outright. Validating here instead
    # would ALSO make a keyfile store caught mid-rotation start locked and tell
    # its operator to run `unlock` on a store that has no passphrase, which is a
    # worse answer than the one the fingerprint would be buying.
    provider: Callable[[], bytes] | None = None
    if key_mode(base) == "keyfile":
        provider = lambda: load_master_key(base)  # noqa: E731 - a def here shadows the annotation

    inputs: _SuccessorInputs | None = None
    roller: ProcessIdentity | None = None
    if predecessor_pid is not None:
        # The roller is our parent at this instant (`_spawn_broker` detaches the
        # session, not the parentage); pinned now, before it can exit and we be
        # re-parented, so CR3's "did the roller die?" asks about the right process.
        roller = process_info(os.getppid())
        inputs = _successor_inputs(base, predecessor_pid)
        if inputs is None:
            logger.warning("secrets: the broker to be replaced is not serving; not starting")
            return 2
    try:
        broker = SecretBroker(
            base,
            key_provider=provider,
            idle_shutdown_s=idle_shutdown_s,
            bind_path=bind_path,
            predecessor=inputs.predecessor if inputs else None,
            expected_sessions=inputs.expected if inputs else None,
            expected_caps=inputs.caps if inputs else None,
            predecessor_version=inputs.version if inputs else "",
            roller=roller,
        )
        broker.start()
    except _BrokerBindRefused as exc:
        logger.warning("%s", exc)
        return BROKER_BIND_REFUSED_EXIT_CODE
    try:
        broker.serve_forever()
    except KeyboardInterrupt:
        broker.stop()
    return 0


__all__ = [
    "BrokerError",
    "SecretBroker",
    "executable_path",
    "lock_path",
    "run_broker",
    "socket_path",
]
