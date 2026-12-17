"""Talking to the broker from a session, a CLI run, or an agent's child.

Design reference: ``docs/design/secret-store.md`` §2.2, §6, §13.

**Every client connects for itself, and this is a security property rather
than a style choice.** Spikes 6 and 7 measured what happens when a connection
is inherited: ``LOCAL_PEERPID`` reports the pid of whoever called ``connect()``,
and that identity outlives the connector, so a process handed a live socket on
fd 3 authenticates as a process that has already exited. An inherited
connection therefore LAUNDERS identity. Nothing in this module caches a
connection across a fork, and nothing passes one to a child.

**The #401 rule is the hard constraint here.** ``AGENTS.md`` records a blocking
``flock`` in the MCP OAuth refresh path deadlocking the TUI's event loop, and
this module runs inside that same process. So: every socket operation has a
hard timeout, the lazy-start lock is ``LOCK_NB`` with a bounded retry and is
never awaited, and no call here can block indefinitely on any outcome —
including the broker being wedged rather than absent, which a naive
"connect and wait" would hang on forever.

**Failure is honest.** When the broker cannot be reached, callers get
:class:`BrokerUnavailable` and the CLI falls back to reading the key file in
``keyfile`` mode. What never happens is a stale or wrong value: there is no
cache to serve from, so "broker down" degrades to "slower path" or to a clear
error in ``passphrase`` mode, never to a plausible wrong answer (§13).

**Where the broker cannot run at all, this module does not pretend otherwise.**
Peer authentication is implemented for darwin and linux only
(:data:`local_operator.secrets.peer.PEER_AUTHENTICATION_SUPPORTED`), so a broker
started anywhere else could only deny every request it received.
:func:`ensure_broker` therefore returns "no broker" there instead of spawning a
daemon nobody can be served by, which is the same answer every caller already
handles: the keyfile tier reads the key file directly and the passphrase tier
raises its own actionable error. The alternative — a module that cannot even be
imported, because ``fcntl`` was a module-scope import — is what this used to be
on Windows, where the failure surfaced as a bare ``ModuleNotFoundError`` from a
credential read (audit D1/B18/A11).
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from local_operator.procstate import detached_popen_kwargs
from local_operator.secrets.errors import (
    BrokerIncompatible,
    BrokerUnavailable,
    SecretStoreError,
    error_for_kind,
)
from local_operator.secrets.peer import PEER_AUTHENTICATION_SUPPORTED
from local_operator.secrets.protocol import (
    BROKER_BIND_REFUSED_EXIT_CODE,
    PROTOCOL_VERSION,
    ROLL_WAIT_S,
    ProtocolError,
    _arm,
    decode_bytes,
    encode_bytes,
    ensure_runtime_dir,
    lock_path,
    recv_frame,
    rolling_path,
    send_frame,
    socket_path,
)

logger = logging.getLogger(__name__)

#: Hard ceiling on reaching the broker. §13 requires a retrieval attempted
#: while the broker is down to return a clear error and NEVER to hang.
CONNECT_TIMEOUT_S = 2.0

#: Hard ceiling on a request/response round trip once connected. Separate from
#: the connect timeout because the failures differ: connect fails fast when
#: nothing listens, while a wedged broker accepts and then never answers, and
#: only this bound covers that.
REQUEST_TIMEOUT_S = 10.0

#: How long to wait for a just-spawned broker to start listening.
STARTUP_TIMEOUT_S = 5.0

#: How long :func:`stop_spawned_broker` waits for the daemon's socket to stop
#: answering after SIGTERM. The SAME bound ``lop secret broker stop`` uses for
#: the same wait (``handlers._BROKER_STOP_TIMEOUT_S``), for the same reason:
#: the broker drains in-flight requests before exiting (§13).
SPAWNED_BROKER_STOP_TIMEOUT_S = 10.0

#: Non-blocking lock retry cadence during lazy start. Ten sessions racing to
#: start a broker must produce ONE broker, and the losers must poll for the
#: winner's socket rather than block on the lock (#401).
_LOCK_POLL_S = 0.05

#: ``socket.AF_UNIX`` is POSIX-only, so the name does not resolve on Windows.
#:
#: Kept as a module constant, and consulted BEFORE the socket is constructed,
#: because the failure it prevents is not a refusal but an ``AttributeError``
#: escaping a call whose every caller expects a graded answer: on the real
#: Windows runner the whole secret store was dead there — ``secret.roundtrip``
#: reported ``module 'socket' has no attribute 'AF_UNIX'`` — and it took
#: ``lop secret status``, ``get`` and ``set`` down with it. Behind this check
#: the same situation arrives as :class:`BrokerUnavailable`, which is the
#: answer the tree is already built around: ``is_running`` returns ``False``,
#: ``broker_status`` returns ``None``, ``ensure_broker`` declines to spawn, and
#: the keyfile tier serves the request with no broker involved at all.
#:
#: Capability, not ``os.name``: what matters is whether this interpreter's
#: ``socket`` module has the address family, which is the thing that would be
#: dereferenced.
_AF_UNIX_AVAILABLE = hasattr(socket, "AF_UNIX")


def _connect(path: Path, timeout: float = CONNECT_TIMEOUT_S) -> socket.socket:
    if not _AF_UNIX_AVAILABLE:
        raise BrokerUnavailable(
            "this platform has no AF_UNIX sockets, so the secret broker cannot be "
            "reached; the keyfile tier needs no broker"
        )
    try:
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    except PermissionError as exc:
        raise BrokerUnavailable(f"cannot create broker connection: {exc}") from exc
    connection.settimeout(timeout)
    try:
        connection.connect(str(path))
    except OSError as exc:
        connection.close()
        raise BrokerUnavailable(f"could not reach the secret broker at {path}: {exc}") from exc
    connection.settimeout(REQUEST_TIMEOUT_S)
    return connection


def request(
    operation: str,
    base: Path | None = None,
    *,
    connection: socket.socket | None = None,
    deadline: float | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Send one request and return the reply, raising on a refusal.

    ``deadline`` (``time.monotonic``) re-arms the socket timeout before the
    send and before EACH receive of the reply (#4389 S5/CR9), and a phase that
    would begin after it never begins; ``None`` is the unclipped request.

    Opens its own connection unless one is supplied, because peer
    authentication happens per connection and a shared one would attribute
    every caller to whoever opened it.

    **No ticket is attached here.** Only ``register`` presents one (see
    :func:`register_session`), and it is deliberately not sent on ``key`` or
    ``retrieve``: the broker does not accept it in place of ancestry on those
    verbs, so including it would put a file secret on the wire for every
    retrieval while buying nothing. A secret that is not needed is not sent.
    """
    owned = connection is None
    link = connection if connection is not None else _connect(socket_path(base))
    try:
        _arm(link, deadline)
        send_frame(link, {"version": PROTOCOL_VERSION, "op": operation, **fields})
        reply = recv_frame(link, deadline)
    except (OSError, ProtocolError, socket.timeout) as exc:
        raise BrokerUnavailable(f"the secret broker did not answer: {exc}") from exc
    finally:
        if owned:
            try:
                link.close()
            except OSError:  # pragma: no cover
                pass
    if not reply.get("ok"):
        message = str(reply.get("error") or "the secret broker refused the request")
        code = reply.get("code")
        if code in ("unauthorized", "unauthenticated"):
            raise BrokerDenied(message)
        if code == "locked":
            raise BrokerLocked(message)
        if code == "version":
            # **A live-but-stale broker is not an unreachable one (Q4).**
            # Falling through to the bare `SecretStoreError` below let
            # `is_running` swallow this into `False`, which every caller reads
            # as "no broker" — and `retrieve_secret` then served the value
            # through the unnotified local decrypt. Its own class keeps that
            # distinction available to the seam.
            raise BrokerIncompatible(message, pid=reply.get("pid"), protocol=reply.get("protocol"))
        if code == "store":
            # The broker names the class it caught; rebuilding it here is what
            # makes the broker and local paths present ONE error taxonomy to
            # callers, so a miss is a miss whichever path served it (R11/Q5).
            raise error_for_kind(reply.get("kind"), message)
        raise SecretStoreError(message)
    return reply


class BrokerDenied(SecretStoreError):
    """The broker authenticated the peer and refused it.

    Distinct from :class:`BrokerUnavailable` on purpose: "you are not a
    descendant of a live lop session" is a policy decision the operator may
    need to act on, while an unavailable broker is an operational condition
    that falls back to the key file. Collapsing the two would hide a denial
    behind a silent fallback, which is the one thing a security boundary must
    not do.
    """


class BrokerLocked(SecretStoreError):
    """The store is hardened and this boot has not been unlocked yet."""


class BrokerRolling(SecretStoreError):
    """A broker roll is in progress and the retrieval could not be served in time.

    Deliberately NOT a :class:`BrokerUnavailable` or :class:`BrokerDenied`
    subclass: those two are exactly what ``access.retrieve_secret`` catches to
    fall back to the UNNOTIFIED local decrypt, and a roll window must never
    reach that fallback (security R1). This class propagates instead.
    """


# ``ROLL_WAIT_S`` (imported from ``protocol`` above, re-exported here for its
# historical callers) is the ceiling on how long a retrieval waits out a roll
# before failing closed, and the ONE client-side budget (review S5): every
# phase is clipped to what remains of it. The successor's hold
# (``broker.ROLL_GRACE_S``) is derived from it with a margin for the redaction
# notice and scheduling (#4389 R3-2), pinned by
# ``test_broker_roll.py::test_hold_plus_notice_fits_the_client_timeout``.


def _expired(deadline: float | None) -> bool:
    """Has a caller's ``time.monotonic`` budget run out? ``None`` never expires."""
    return deadline is not None and time.monotonic() >= deadline


def _pause(seconds: float, deadline: float | None) -> None:
    """Sleep ``seconds``, but never past a caller's deadline (#4389 S5/CR9)."""
    if deadline is not None:
        seconds = min(seconds, deadline - time.monotonic())
    if seconds > 0:
        time.sleep(seconds)


def rolling_in_progress(base: Path | None = None) -> bool:
    """Is a broker roll under way for this store right now?

    The sentinel carries its own deadline, so one left behind by a roller that
    died does not hold retrievals hostage: past its deadline it is ignored.
    Unreadable or malformed counts as NOT rolling — the sentinel can only make
    a caller wait, so ignoring a bad one restores today's behaviour, never a
    looser one.
    """
    import json

    try:
        payload = json.loads(rolling_path(base).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    deadline = payload.get("deadline") if isinstance(payload, dict) else None
    return isinstance(deadline, (int, float)) and time.time() < deadline


def is_running(base: Path | None = None, *, deadline: float | None = None) -> bool:
    """Is a USABLE broker listening right now? Never raises, never blocks long.

    ``deadline`` (``time.monotonic``) clips the ping to a caller's total budget;
    see :func:`_bounded_request`.

    **A version-incompatible broker propagates rather than reporting False
    (Q4).** It is listening, so answering ``False`` — the same answer given for
    an empty socket path — laundered "live but unusable" into "unreachable",
    and :func:`~local_operator.secrets.access.retrieve_secret` keys its
    fallback on exactly that distinction: an unreachable broker degrades to the
    unnotified local decrypt, which is correct for an outage and is the Q3
    defect for a daemon that is right there and refusing. Callers that only
    want a liveness bool and genuinely do not care about the reason catch
    :class:`BrokerIncompatible` themselves, where the choice is visible.
    """
    try:
        _bounded_request("ping", base, deadline)
    except BrokerIncompatible:
        raise
    except SecretStoreError:
        return False
    return True


def _bounded_request(
    operation: str, base: Path | None, deadline: float | None, **fields: Any
) -> dict[str, Any]:
    """:func:`request`, with connect AND reply clipped to a ``time.monotonic`` deadline.

    **Why (QA Q2, #4388 R1).** A caller with a total budget — a retrieval inside
    a session, or one that met a roll — must not hand a silent broker a fresh
    :data:`REQUEST_TIMEOUT_S` per round trip: QA measured a read stall 14 s
    behind a successor that went quiet after the rename, all of it in the
    liveness ``ping`` that ran before any budget started. ``None`` keeps the
    ordinary unclipped request.

    **No work after expiry (#4389 S5/CR9).** An exhausted budget is refused
    BEFORE the connect, as :class:`BrokerUnavailable` (what every caller already
    handles for "no answer"); the earlier 100 ms floor turned an exhausted
    budget into one more attempt per phase. The connect gets what remains, and
    :func:`request` re-arms the remainder before the send and each receive, so a
    reply split across several receives cannot spend the budget once per
    receive.
    """
    if deadline is None:
        return request(operation, base, **fields)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise BrokerUnavailable(
            f"the time allowed for the secret broker ran out before {operation!r} could be sent"
        )
    link = _connect(socket_path(base), timeout=min(CONNECT_TIMEOUT_S, remaining))
    try:
        link.settimeout(REQUEST_TIMEOUT_S)
        return request(operation, base, connection=link, deadline=deadline, **fields)
    finally:
        try:
            link.close()
        except OSError:  # pragma: no cover
            pass


def broker_status(base: Path | None = None) -> dict[str, Any] | None:
    """The broker's own view of itself, or ``None`` when it is not running.

    A version-mismatched daemon cannot answer ``status`` — the gate runs before
    the operation — so its pid is synthesised from the refusal instead, which
    is the whole reason the broker attaches one. Reporting ``None`` here would
    tell ``lop secret broker stop`` that nothing was running while a daemon
    held the socket, leaving the operator with no way to clear the skew that
    the version message tells them to clear.
    """
    try:
        return request("status", base)
    except BrokerIncompatible as exc:
        if not isinstance(exc.pid, int):
            return None
        return {"running": True, "pid": exc.pid, "protocol": exc.protocol, "incompatible": True}
    except SecretStoreError:
        return None


def _alive(base: Path | None, deadline: float | None) -> bool:
    # The deadline is passed only when there is one, so the many test doubles
    # (and any embedder) that stand in for ``is_running(base)`` keep working.
    if deadline is None:
        return is_running(base)
    return is_running(base, deadline=deadline)


def ensure_broker(
    base: Path | None = None,
    *,
    timeout: float = STARTUP_TIMEOUT_S,
    deadline: float | None = None,
) -> bool:
    """Start a broker if none is listening. Returns True when one is up.

    ``deadline`` (``time.monotonic``) bounds every liveness ping and the spawn
    poll by a caller's TOTAL budget (QA Q2): without it the first ping alone
    could spend :data:`REQUEST_TIMEOUT_S` against a broker that accepts and
    never answers. ``None`` is today's behaviour.

    **The lock is non-blocking, deliberately (#401).** Ten sessions may reach
    this at once and exactly one must spawn a daemon. A blocking ``flock``
    would do that too — and is precisely the construct that froze the TUI in
    #401, because this runs on the session's thread. So the winner takes
    ``LOCK_EX | LOCK_NB``; every loser skips the spawn entirely and polls for
    the winner's socket, bounded by ``timeout``. No caller ever waits on the
    lock itself, so a holder that wedges costs a bounded delay rather than a
    deadlock.

    **A version-incompatible daemon raises out of here rather than returning
    False (Q4).** Returning False would send this function on to spawn a
    replacement that cannot bind — the stale daemon holds the socket — and
    then, after burning the full ``timeout``, report "no broker" to a caller
    that degrades to an unnotified local read. Propagating is both faster and
    the only answer that lets the seam tell the operator what is actually
    wrong.

    **On a platform without peer authentication this returns False instead of
    spawning, and that is the correct end state rather than a degradation.**
    A broker is only worth starting where it can attribute a caller
    (:data:`local_operator.secrets.peer.PEER_AUTHENTICATION_SUPPORTED`); where
    it cannot, it would deny every request it ever received, so spawning one
    buys a daemon nobody can be served by. Returning False is exactly what
    every caller already reads as "no broker", so the keyfile tier falls back
    to the documented local read (``access.master_key_for``/``retrieve_secret``)
    and the passphrase tier raises its own actionable error. Refusing HERE
    rather than deep inside a spawn is what keeps the failure early and free of
    side effects.
    """
    if _alive(base, deadline):
        return True
    # #4389 S5/CR9: a first ping that spent the whole budget (a silent broker
    # holds it for every second it has) must not be followed by a re-ping, a
    # spawn and a poll the caller has no time left for.
    if _expired(deadline):
        return False

    if not PEER_AUTHENTICATION_SUPPORTED:
        logger.debug(
            "not starting the secret broker on %s: peer authentication is not "
            "implemented there, so it could not serve any caller",
            sys.platform,
        )
        return False

    # ``fcntl`` is POSIX-only and is imported HERE rather than at module scope.
    # The module-level import this replaces made the client — and through it
    # every credential read — unimportable on Windows, where the failure
    # surfaced as a bare ``ModuleNotFoundError`` from a property of the agent
    # loop rather than as anything an operator could act on. It cannot simply
    # be guarded with a ``None`` test: the early return above means this line is
    # only ever reached on a platform that has ``fcntl``, so a fallback branch
    # would be unreachable code pretending to be a fallback.
    import fcntl

    from local_operator.secrets.keys import ensure_secrets_dir, secrets_dir

    ensure_secrets_dir(base)
    try:
        lock_file = lock_path(base)
        # The lock follows the socket into the short fallback directory when the
        # config path is too deep for sun_path; that directory must exist and be
        # ours before a lock file is opened inside it.
        if lock_file.parent != secrets_dir(base):
            ensure_runtime_dir(lock_file.parent)
        handle = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o600)
    except (PermissionError, BrokerUnavailable):
        # A denied rendezvous cannot be started; ownership/protocol failures
        # are deliberately not treated as a missing broker.
        return _alive(base, deadline)
    poll_until = time.monotonic() + timeout
    if deadline is not None:
        poll_until = min(poll_until, deadline)
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            # Someone else is starting one. Poll for their socket instead of
            # waiting on the lock.
            while time.monotonic() < poll_until:
                if _alive(base, deadline):
                    return True
                _pause(_LOCK_POLL_S, poll_until)
            return False
        # Won the race. Re-check: the previous holder may have started one
        # between our ping and our lock acquisition.
        if _alive(base, deadline):
            return True
        # Never SPAWN once the budget is gone (#4389 S5/CR9): the re-check above
        # can itself spend what was left, and a daemon started for a caller
        # that has already given up is a side effect nobody waits for.
        if _expired(deadline):
            return False
        proc = _spawn_broker(base)
        _record_spawn(base, proc.pid)
        while time.monotonic() < poll_until:
            if _alive(base, deadline):
                return True
            # Wake on child exit rather than sleeping a full socket poll interval
            # after a kernel refusal. wait() also reaps our own failed starter.
            try:
                status = proc.wait(timeout=max(0, min(_LOCK_POLL_S, poll_until - time.monotonic())))
            except subprocess.TimeoutExpired:
                continue
            if status == BROKER_BIND_REFUSED_EXIT_CODE:
                return _alive(base, deadline)
            # Our child is gone, but an earlier starter may still be binding.
            # Keep checking the socket at its normal cadence until the deadline.
            _pause(_LOCK_POLL_S, poll_until)
        return False
    finally:
        try:
            fcntl.flock(handle, fcntl.LOCK_UN)
        finally:
            os.close(handle)


@dataclass(frozen=True)
class SpawnedBroker:
    """A broker THIS process started: which daemon, for which store."""

    #: The MOST RECENT spawn for this store. Kept for callers that name "the
    #: broker" in a log; ownership is decided on :attr:`pids`, never on this.
    pid: int
    base: Path | None
    #: The pid of the process that did the spawning. ``fork`` copies the
    #: registry below into the child, and a copied entry must not make the
    #: child an owner (it would let two processes each believe the daemon is
    #: theirs to stop), so ownership is re-checked against ``os.getpid()``.
    spawner_pid: int
    #: EVERY daemon this process spawned for this store and has not settled,
    #: oldest first (``pid`` is the last). More than one is normal, not an
    #: error: ``ensure_broker`` gives a spawn a bounded wait, and a daemon
    #: slower than that wait (a loaded campaign host) makes the next call
    #: spawn again. Whichever of them binds the socket is still one this
    #: process started -- typically the FIRST, with the later one exiting on
    #: the bind. Remembering only the latest made the owner disown the very
    #: daemon it leaked (PR #4236 QA Q1: ``replaced``, first spawn left
    #: listening with ppid 1).
    pids: tuple[int, ...] = ()


#: Brokers this process started, keyed by socket path (one daemon per store).
#:
#: A PASSIVE record: nothing in an ordinary session reads it, so recording a
#: spawn changes no behaviour there -- the broker still outlives its starter,
#: which is its whole purpose for an operator's store. It exists for the one
#: caller that must take a broker's lifetime back (:func:`stop_spawned_broker`,
#: used by an evaluation episode over its scratch store), and it is what makes
#: that caller's rule checkable: "started by me" is a fact recorded at the
#: spawn, never an inference from "nothing was listening a moment ago", which
#: two processes racing the same lazy start would both conclude.
_SPAWNED_BROKERS: dict[str, SpawnedBroker] = {}


def _record_spawn(base: Path | None, pid: int | None) -> None:
    # ``pid`` is None only for a spawn seam that reports nothing (a test
    # double); an unrecorded spawn is simply one nobody may stop.
    if isinstance(pid, int):
        key = str(socket_path(base))
        me = os.getpid()
        earlier = _SPAWNED_BROKERS.get(key)
        # A re-spawn for the same store EXTENDS the record (see
        # ``SpawnedBroker.pids``). An entry a ``fork`` copied in is another
        # process's history and is replaced, not extended.
        history = earlier.pids if earlier is not None and earlier.spawner_pid == me else ()
        _SPAWNED_BROKERS[key] = SpawnedBroker(
            pid=pid, base=base, spawner_pid=me, pids=(*history, pid)
        )


def spawned_brokers() -> dict[str, SpawnedBroker]:
    """The brokers THIS process started and has not yet settled, by socket path.

    A snapshot: a caller that wants "the brokers started during my scope"
    diffs two of these (``evaluation.runner.host_secrets.owned_broker_scope``).
    Entries a ``fork`` copied in from a parent are not this process's and are
    left out.
    """

    me = os.getpid()
    return {key: entry for key, entry in _SPAWNED_BROKERS.items() if entry.spawner_pid == me}


class SpawnedBrokerStop(NamedTuple):
    """What :func:`settle_spawned_broker` decided, and about which daemon."""

    #: The token documented on :func:`settle_spawned_broker`.
    outcome: str
    #: The pid of THIS process's daemon the outcome is about: the one the
    #: socket's holder just reported, when that is one this process spawned
    #: (``stopped`` / ``timeout`` / ``in-use`` / ``holds-unlock``, and a
    #: ``not-spawned-here`` narrowed out by ``owned_pids``). ``None`` when no
    #: daemon of ours holds the socket (never spawned, ``already-gone``,
    #: ``replaced``) -- a foreign or dead pid is deliberately not reported as
    #: "ours", so a log line built from this can never name the wrong process.
    pid: int | None


def stop_spawned_broker(
    base: Path | None = None, *, timeout: float = SPAWNED_BROKER_STOP_TIMEOUT_S
) -> str:
    """:func:`settle_spawned_broker`, for a caller that wants only the token."""

    return settle_spawned_broker(base, timeout=timeout).outcome


def settle_spawned_broker(
    base: Path | None = None,
    *,
    timeout: float = SPAWNED_BROKER_STOP_TIMEOUT_S,
    owned_pids: Collection[int] | None = None,
) -> SpawnedBrokerStop:
    """Stop the broker THIS process started for ``base`` -- and only that one.

    WHY THIS EXISTS. The broker is detached and idles for 30 minutes on
    purpose: an operator's sessions share it. An evaluation episode resolves
    its secrets against a per-episode SCRATCH store, so that same laziness
    left one ``secrets.brokerd`` per episode behind (measured on v0.107.2),
    each holding a socket for a store nothing would ever read again. This is
    the primitive that lets the starter end what it started; it is never
    called by an ordinary session.

    ``owned_pids`` narrows the claim to some of this process's spawns: a scope
    that opened after an earlier spawn for the same store owns only the
    daemons started inside it, and must not stop its outer owner's. ``None``
    claims every spawn on record.

    It refuses far more readily than it stops. The outcome token is returned
    verbatim (with the pid it is about) so the caller can record the reason:

    - ``"not-spawned-here"`` -- this process did not start a broker for
      ``base``, or the one holding the socket is a spawn of this process that
      ``owned_pids`` leaves out. A broker it merely ATTACHED to (the operator's
      own, another episode's) is never signalled, whatever its state.
    - ``"already-gone"`` -- ours no longer answers (idle timer, crash, an
      operator's ``broker stop``). No signal: its pid may be anything by now.
    - ``"replaced"`` -- a broker answers on the socket but reports a pid this
      process NEVER spawned: ours exited and someone else's took the path. The
      live ``status`` read is what makes the kill exact -- the pid signalled is
      always the one the daemon holding this socket just reported, and only
      when that pid is on this process's own spawn record
      (``SpawnedBroker.pids``: any of its spawns may be the one that bound,
      not just the latest). A remembered number is never signalled.
    - ``"in-use"`` -- a session other than this process registered with it, or
      the daemon could not say who has (a version-skewed daemon answers with
      no ``sessions`` list at all; "unknown" is not "nobody"). Started here,
      then adopted (an operator opened a session on the same store): stopping
      it would cut a live session off, so it keeps the ordinary idle lifetime
      instead.
    - ``"holds-unlock"`` -- the store is in the passphrase tier, where the
      broker's memory is the ONLY copy of the operator's unlock. Nothing here
      can recreate that, so such a broker is never stopped.
    - ``"stopped"`` / ``"timeout"`` -- SIGTERM was sent (the daemon's clean
      path: ``brokerd`` turns it into the Ctrl-C shutdown and removes its
      socket); the socket then stopped answering, or did not within
      ``timeout``. A timeout is reported, never escalated to SIGKILL: a broker
      draining a request is still the store's only notifier.

    A concurrent client that was mid-request when the daemon exits sees an
    unreachable broker, which ``access.retrieve_secret`` already treats as an
    outage (it restarts one lazily, or reads locally in the keyfile tier).
    """

    key = str(socket_path(base))
    entry = spawned_brokers().get(key)
    if entry is None:
        return SpawnedBrokerStop("not-spawned-here", None)
    try:
        status = broker_status(base)
    except SecretStoreError:
        status = None
    if status is None:
        _SPAWNED_BROKERS.pop(key, None)
        return SpawnedBrokerStop("already-gone", None)
    live = status.get("pid")
    # ``pids`` is empty only for an entry built without it (a hand-made record);
    # such an entry owns exactly its ``pid``.
    spawned_here = entry.pids or (entry.pid,)
    if not isinstance(live, int) or live not in spawned_here:
        # Settled either way: no daemon we started holds the socket any more.
        _SPAWNED_BROKERS.pop(key, None)
        return SpawnedBrokerStop("replaced", None)
    if owned_pids is not None and live not in owned_pids:
        # Ours as a process, not this caller's: the record stays for its owner.
        return SpawnedBrokerStop("not-spawned-here", live)
    sessions = status.get("sessions")
    if not isinstance(sessions, list):
        # FAIL CLOSED. ``broker_status`` answers for a version-skewed daemon
        # with a synthesised ``{"pid", "incompatible": True}`` that carries no
        # ``sessions``; reading that as an empty list would SIGTERM a broker
        # without knowing who registered with it (PR #4236 review m1).
        return SpawnedBrokerStop("in-use", live)
    if any(pid != os.getpid() for pid in sessions):
        return SpawnedBrokerStop("in-use", live)
    from local_operator.secrets.keys import key_mode

    try:
        if key_mode(base) == "passphrase":
            return SpawnedBrokerStop("holds-unlock", live)
    except (SecretStoreError, OSError, ValueError):
        # A tier that cannot be read cannot be shown to be the recreatable one.
        return SpawnedBrokerStop("holds-unlock", live)
    try:
        os.kill(live, signal.SIGTERM)
    except ProcessLookupError:
        _SPAWNED_BROKERS.pop(key, None)
        return SpawnedBrokerStop("already-gone", None)

    # ``is_running`` propagates a version refusal; here the only question is
    # whether the socket still answers AT ALL (the ``_stop_broker`` rule).
    def still_up() -> bool:
        try:
            return is_running(base)
        except SecretStoreError:
            return True

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and still_up():
        time.sleep(_LOCK_POLL_S)
    if still_up():
        return SpawnedBrokerStop("timeout", live)
    _SPAWNED_BROKERS.pop(key, None)
    return SpawnedBrokerStop("stopped", live)


def _broker_cwd() -> str:
    """Return a neutral working directory for the detached secret broker.

    ``"/"`` on POSIX and the current drive root (e.g. ``"C:\\\\"``) on Windows.
    Because the detached broker outlives its starter for up to
    ``IDLE_SHUTDOWN_S``, inheriting the caller's ``cwd`` would pin temporary
    directories or Git worktrees open and make Guard's ``cwd_holders`` check
    see a live foreign process inside an otherwise-clean worktree.
    """
    return os.path.abspath(os.sep)


def _normalize_extra_args(extra_args: tuple[str, ...]) -> tuple[str, ...]:
    """Anchor relative ``--bind`` socket paths before spawning from a neutral ``cwd``.

    Uses :func:`os.path.abspath` rather than :meth:`Path.resolve` so already-
    absolute macOS symlinked paths (e.g. ``/var/folders/...``) are never
    rewritten into ``/private/var/folders/...``, keeping
    ``_runtime_fallback_dir``'s SHA-256 socket-path digest identical between
    parent and child.
    """
    normalized: list[str] = []
    index = 0
    total = len(extra_args)
    while index < total:
        arg = extra_args[index]
        if arg == "--bind" and index + 1 < total:
            value = extra_args[index + 1]
            normalized.append(arg)
            normalized.append(
                os.path.abspath(value) if value and not os.path.isabs(value) else value
            )
            index += 2
            continue
        if arg.startswith("--bind="):
            value = arg[len("--bind=") :]
            anchored = os.path.abspath(value) if value and not os.path.isabs(value) else value
            normalized.append(f"--bind={anchored}")
            index += 1
            continue
        normalized.append(arg)
        index += 1
    return tuple(normalized)


def _prepare_broker_env(base: Path | None) -> dict[str, str]:
    """Build the broker subprocess environment with cwd-independent paths.

    Anchors relative config, temp and ``PYTHONPATH`` entries with
    :func:`os.path.abspath` (never :meth:`Path.resolve`, which would rewrite
    macOS ``/var/folders`` symlinks and break ``_runtime_fallback_dir``'s
    socket-path digest). Preserves implicit-``cwd`` package import only when
    ``local_operator`` was imported strictly via ``""`` in an uninstalled
    checkout.
    """
    from local_operator.paths import CONFIG_DIR_ENV

    environment = os.environ.copy()
    if base is not None:
        environment[CONFIG_DIR_ENV] = os.path.abspath(base)
    else:
        raw_cfg = environment.get(CONFIG_DIR_ENV)
        if raw_cfg and not os.path.isabs(raw_cfg):
            environment[CONFIG_DIR_ENV] = os.path.abspath(raw_cfg)

    for temp_var in ("TMPDIR", "TEMP", "TMP"):
        raw_temp = environment.get(temp_var)
        if raw_temp and not os.path.isabs(raw_temp):
            environment[temp_var] = os.path.abspath(raw_temp)

    raw_pythonpath = environment.get("PYTHONPATH")
    if raw_pythonpath:
        entries = [os.path.abspath(part or ".") for part in raw_pythonpath.split(os.pathsep)]
        environment["PYTHONPATH"] = os.pathsep.join(entries)

    pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        cwd_real = os.path.realpath(os.getcwd())
    except OSError:
        cwd_real = None
    pkg_real = os.path.realpath(pkg_root)
    if cwd_real is not None and pkg_real == cwd_real:
        reachable_sys_paths = {os.path.realpath(p) for p in sys.path[1:] if p and os.path.isdir(p)}
        has_editable_hook = any(
            "editable" in repr(item).lower() and "local_operator" in repr(item).lower()
            for item in (*sys.path, *sys.meta_path)
        )
        if pkg_real not in reachable_sys_paths and not has_editable_hook:
            existing = [p for p in environment.get("PYTHONPATH", "").split(os.pathsep) if p]
            if pkg_real not in {os.path.realpath(p) for p in existing}:
                existing.append(pkg_root)
                environment["PYTHONPATH"] = os.pathsep.join(existing)

    return environment


def _spawn_broker(base: Path | None, extra_args: tuple[str, ...] = ()) -> subprocess.Popen[bytes]:
    """Launch a detached broker process.

    ``start_new_session`` detaches it from this process group so the daemon
    does not die with the session that happened to start it, and does not take
    the session's SIGINT. Its streams go to ``devnull``: a daemon inheriting
    the TUI's stdout would paint over the interface, and inheriting its stdin
    would let it steal keystrokes.

    Note the asymmetry with the ancestry rule this feature is built on: the
    broker being detached is correct (it must outlive its starter), while a
    CLIENT being detached is exactly the attacker shape spike 9 denies. They
    are different processes with different requirements.

    **The child names itself in ``ps``, and that is a bug fix rather than
    decoration (issue #958).** Both axes used to be the interpreter, and in any
    process that has been through :func:`procname.reexec_branded` — every real
    ``lop`` launch — ``sys.executable`` is the branded hardlink, so this spawn
    produced a process whose whole identity in a process listing was the product
    name, with nothing to say it was a broker or which store it held. That is
    precisely the unexplained ``Local Operator`` child every pre-#954 CI
    teardown listed, and on Linux ``comm`` truncates at 15 bytes, so no two
    branded children could be told apart there either.

    :func:`_broker_identity` now resolves both axes in one call, the same way
    every other spawn site in this project does — and WHAT THE ROW READS
    DEPENDS ON THE PLATFORM, because only one of the two rungs has an image to
    ride with:

    - **macOS, where the branded link can be planted**, both axes are the
      product's: ``Local Operator`` on the IMAGE axis (``ps -o ucomm``, Activity
      Monitor) and ``Local Operator [secret broker] store=…`` in ``ps -o
      args``. The store digest is what separates one broker from another, which
      ``comm``'s 15-byte truncation cannot.
    - **off macOS there is no image, so there is no label either** (the ladder
      in :mod:`local_operator.procname`): the broker gets today's unlabelled
      command line, ``<interpreter> -m local_operator.secrets.brokerd`` with
      ``executable=None``. It is still identifiable there, on the axis that
      exists — ``comm`` carries the brand, set in the child by
      :func:`procname.brand_this_process` — and ``ps -o args`` still names the
      module. What it loses is the digest, and that cost is the measured one in
      :func:`_broker_identity`.
    """
    environment = _prepare_broker_env(base)
    normalized_args = _normalize_extra_args(extra_args)
    identity_base = Path(os.path.abspath(base)) if base is not None else None
    argv0, executable = _broker_identity(identity_base)
    with open(os.devnull, "rb") as devnull_in, open(os.devnull, "wb") as devnull_out:
        process = subprocess.Popen(
            # ``argv0``/``executable`` are the two independent name axes of
            # :mod:`local_operator.procname`, resolved as a PAIR by
            # ``_broker_identity`` and passed straight through. Never re-decorate
            # ``argv[0]`` here: a label handed over without the image it rides
            # with costs the child its ``sys.executable`` on Linux (the #1162
            # blocker, measured — see ``_broker_identity``), and ``executable=``
            # is the only thing that lets ``argv[0]`` stop being a path at all.
            # ``normalized_args`` is the roller's successor switches
            # (``secrets.roll``), with relative ``--bind`` values anchored before
            # spawning under the neutral ``cwd``; empty for ordinary lazy starts.
            [argv0, "-m", "local_operator.secrets.brokerd", *normalized_args],
            executable=executable,
            # Neutral root cwd: the detached broker lives up to ``IDLE_SHUTDOWN_S``
            # after its starter exits and must never pin a caller's Git worktree or
            # temp dir open. Relative config/temp/bind/PYTHONPATH paths were already
            # anchored via ``os.path.abspath`` (preserving macOS symlinked digests).
            cwd=_broker_cwd(),
            stdin=devnull_in,
            stdout=devnull_out,
            stderr=devnull_out,
            # REAL detachment, per platform (``procstate``), rather than the
            # literal ``start_new_session=True`` this used to carry: that flag
            # is POSIX-only and Windows IGNORES it silently, so the broker — a
            # process whose whole purpose is to outlive its caller — would
            # have kept this process's console on the one platform where a
            # console close is the ordinary way a terminal goes away.
            **detached_popen_kwargs(),
            env=environment,
            close_fds=True,
        )
    return process


def _broker_identity(base: Path | None) -> tuple[str, str | None]:
    """``(argv[0], executable)`` for a broker serving ``base``.

    Resolved through :func:`procname.spawn_identity` so this spawn follows the
    same rule as every other one in the tree: **the label rides with the
    image**, and with no plantable image the broker gets no label at all.

    THE MEASUREMENT BEHIND THAT RULE, because this site used to be the one
    exception and the exception was justified by the opposite reading. On Linux
    CPython derives ``sys.executable`` from ``argv[0]``, so a labelled
    ``argv[0]`` leaves the child with an EMPTY ``sys.executable``; #1162's round
    one hit it on CI as ``PermissionError: [Errno 13] Permission denied: ''``
    (the eval worker spawning this very broker with ``executable=``), and macOS
    cannot see it at all because it resolves the interpreter from the EXECUTED
    IMAGE. The image is therefore what buys the label, and there is nothing to
    buy it with on Linux — ``procname.branded_link_path`` returns ``None`` off
    darwin.

    Why the label is not simply kept there anyway, as this site used to do: the
    emptiness is harmless to today's broker (measured — ``brokerd``/``broker``
    read ``sys.executable`` nowhere, spawn nothing, and ``executable_path()``
    reads ``/proc/<pid>/exe`` for the audit row of a PEER), but "harmless today"
    is a poor contract for a detached daemon whose failures are silent and which
    is already a rung in this product's own failure chain. On Linux the row
    loses the digest, not its identifiability: ``brokerd.main`` calls
    :func:`procname.brand_this_process`, so ``comm`` carries the brand
    (15-byte truncation — the brand and nothing more, which is why the detail
    lives in argv where there is one), and ``ps -o args`` still names the
    module.

    Nothing discovers, addresses or reaps a broker by reading its argv text, so
    moving between the labelled and unlabelled shapes is not a reaping hazard
    either way: ``lop secret broker stop`` asks the socket for the pid and sends
    ``SIGTERM`` (``handlers._stop_broker``), and the tree contains no
    ``pgrep``/``pkill`` against this label.

    The store digest comes from the SAME derivation
    :func:`local_operator.secrets.protocol._runtime_fallback_dir` uses for the
    socket directory name, so the row in ``ps`` and the directory under
    ``TMPDIR`` carry the same identifier and an operator can match one to the
    other. It is a digest and not the path itself because argv is world-readable
    and a config dir can name a user or a project.

    Never raises: any failure — the digest, the plant, the template — degrades to
    exactly today's unlabelled command line, ``[sys.executable, "-m", …]`` with
    no ``executable=`` (``None`` is what ``subprocess`` treats as unset). A
    daemon must never fail to start over its own decoration.
    """
    try:
        import hashlib

        from local_operator import procname
        from local_operator.secrets.keys import secrets_dir

        digest = hashlib.sha256(str(secrets_dir(base)).encode("utf-8")).hexdigest()[:12]
        return procname.spawn_identity(procname.LABEL_BROKER, digest=digest)
    except Exception:  # noqa: BLE001 — a name is decoration, never a failure
        return sys.executable, None


def fetch_master_key(base: Path | None = None, *, deadline: float | None = None) -> bytes:
    """Ask the broker for the master key, for a caller it has authorized.

    ``deadline`` clips connect, send and every receive to a caller's budget
    (#4389 Q4); ``None`` is the ordinary request.
    """
    reply = _bounded_request("key", base, deadline)
    key = reply.get("key")
    if not isinstance(key, str):
        raise SecretStoreError("the broker returned no key material")
    return decode_bytes(key)


def retrieve(
    name: str,
    base: Path | None = None,
    *,
    role: str = "agent",
    deadline: float | None = None,
    observed_roll: bool = False,
) -> bytes:
    """Fetch one secret's value through the broker.

    Routed through the broker rather than decrypted locally so the §6
    notification fires: the broker tells the owning session to redact this
    value and waits for its ack before this call returns. That ordering is why
    a value fetched inside ``$( )`` cannot reach the transcript ahead of the
    filter that scrubs it.

    ``role`` is carried across the wire so the broker applies the namespace
    check on ITS side too: the broker is the process that holds the key, so a
    check that lived only in the client would be decoration for anyone who
    spoke the protocol directly.

    ``deadline`` (``time.monotonic``) is a caller's TOTAL budget: every connect
    and reply is clipped to it, and a roll is waited out only within it. The
    fail-closed path inside a session passes one so its whole wait stays one
    bound (#4388 R1); ``None`` keeps today's behaviour outside a roll.

    ``observed_roll`` says the CALLER already saw the roll sentinel (#4389 S8):
    a sentinel that expires between that observation and this call must not
    reset the "a roll was seen" bit, or a silence would again fall open.
    """
    reply = _retrieve_through_roll(
        name, base, role=role, deadline=deadline, observed_roll=observed_roll
    )
    value = reply.get("value")
    if not isinstance(value, str):
        raise SecretStoreError("the broker returned no value")
    return decode_bytes(value)


def _retrieve_through_roll(
    name: str,
    base: Path | None,
    *,
    role: str,
    deadline: float | None = None,
    observed_roll: bool = False,
) -> dict[str, Any]:
    """One ``retrieve`` request that WAITS OUT a broker roll instead of failing open.

    **Why (security R1).** During a roll a descendant can meet a broker that
    does not yet know its session (it has not re-registered) or, at worst, no
    answer at all. Either becomes ``BrokerDenied``/``BrokerUnavailable``, and
    ``access.retrieve_secret`` turns both into an UNNOTIFIED local decrypt in
    the keyfile tier — the transcript leak §6 exists to prevent. So while
    the roll sentinel is present the request is retried for up to
    :data:`ROLL_WAIT_S`. Once a roll has been SEEN — by the caller or by any
    attempt here — a denial or a silence is retried until that budget runs
    out and then answered with :class:`BrokerRolling`, which no fallback
    catches; only a served value or a structural refusal ends the wait early.
    Outside a roll and without a caller ``deadline`` this is exactly one
    ``request`` — no behaviour change.
    """
    # **One budget, and silence never falls open once a roll was seen (review
    # S5/CR1, S8/CR8/CR9).** `seen_roll` is seeded BEFORE the first attempt (one
    # small file read): a held first attempt that overran the hold used to time
    # out after the sentinel expired with `seen_roll` still False, and that
    # `BrokerUnavailable` reached the fallback. Seeded, the first attempt is
    # also clipped like every retry, so a retrieval that meets a roll costs at
    # most ~ROLL_WAIT_S in total, not REQUEST_TIMEOUT_S plus retries. A
    # `BrokerUnavailable` raised once a roll was observed is answered with
    # `BrokerRolling`, never re-raised into the fallback. **So is a DENIAL
    # (#4389 S8, security r4).** The successor's hold only protects lineages it
    # EXPECTS; a late, unmarked lineage (roll.py's S6 tail) is denied once the
    # hold ends, and a re-raised denial is exactly what `access.retrieve_secret`
    # turns into an unnotified keyfile decrypt. A denial after a seen roll
    # therefore does not prove a local decrypt is safe: it is retried within
    # the same budget (the session may still re-register) and then refused.
    # Only a call that saw NO roll re-raises, keeping §8's keyfile fallback.
    seen_roll = observed_roll or rolling_in_progress(base)
    if deadline is None and seen_roll:
        deadline = time.monotonic() + ROLL_WAIT_S
    while True:
        try:
            return _bounded_request("retrieve", base, deadline, name=name, role=role)
        except (BrokerUnavailable, BrokerDenied) as exc:
            rolling = rolling_in_progress(base)
            seen_roll = seen_roll or rolling
            if not seen_roll:
                raise
            if deadline is None:
                deadline = time.monotonic() + ROLL_WAIT_S
            if time.monotonic() >= deadline:
                raise BrokerRolling(
                    "the secret broker is being replaced by an update and did not finish "
                    f"within {ROLL_WAIT_S:g}s; retry in a moment"
                ) from exc
            _pause(0.1, deadline)


def unlock(passphrase: str, base: Path | None = None) -> None:
    """Unwrap a hardened store's key into the broker's memory for this boot."""
    request("unlock", base, passphrase=passphrase)


#: What this client declares at registration (see ``broker.KNOWN_CAPS``).
#: ``reroll``: :class:`~local_operator.secrets.session.SessionRegistration`
#: re-registers with a successor broker on its own when its channel closes.
REGISTRATION_CAPS = ("reroll",)


def register_session(
    base: Path | None = None, *, session_id: str | None = None
) -> socket.socket | None:
    """Register this process as a live lop session; returns the channel.

    The channel-only form, kept for callers that do not re-register; see
    :func:`register_session_channel` for the full contract.
    """
    # S2/CR5: this form hands back a bare channel that NOTHING re-registers, so
    # it must not advertise ``reroll`` — otherwise a roller counts it as
    # capable, rolls, and the session is silently stranded instead of being
    # named in the deferral (security R7).
    registered = register_session_channel(base, session_id=session_id, caps=())
    return registered[0] if registered is not None else None


# A broker keeps just one registration per PID. Track the actual socket (not
# a session ID, which can be absent or reused) at the common handshake, so
# even a channel-only caller immediately supersedes the previous redactor.
# Never keep a channel alive here: dropping it must still deregister the PID.
_registration_lock = threading.RLock()
_registered_channels = weakref.WeakValueDictionary[Path, socket.socket]()


def _current_registration(base: Path | None, channel: socket.socket) -> bool:
    from local_operator.secrets.keys import store_path

    with _registration_lock:
        return _registered_channels.get(store_path(base).resolve()) is channel


def register_session_channel(
    base: Path | None = None,
    *,
    session_id: str | None = None,
    ensure: bool = True,
    caps: tuple[str, ...] = REGISTRATION_CAPS,
) -> tuple[socket.socket, int | None] | None:
    """Register this process as a live lop session; returns ``(channel, broker pid)``.

    The returned socket is the session's notification channel and MUST be kept
    open: closing it deregisters the session, at which point its descendants
    stop being authorized. The caller reads :func:`read_notification` from it.

    Returns ``None`` when no broker could be started, so a session boots
    normally without a store rather than failing — the store is an optional
    capability, not a boot dependency (§13).

    The registration ticket is read from the 0700 secrets directory and
    presented here; a caller that cannot read it is not entitled to register
    (review R1). Failing to read it returns ``None`` for the same reason a
    missing broker does: no store this boot, but the session still starts.

    The second element is the answering broker's pid (``None`` from a broker
    too old to report it), which is how a re-registering session tells a
    successor from the broker that revoked it.

    ``ensure=False`` is the RE-registration path: it never starts a broker, so
    ``lop secret broker stop`` still means stop — a session whose broker was
    stopped on purpose must not resurrect one.
    """
    from local_operator.secrets.keys import store_path

    if ensure and not ensure_broker(base):
        return None
    # Serialize the handshake, not just the assignment: concurrent responses
    # need not otherwise arrive in the broker's replacement order.
    path = store_path(base).resolve()
    with _registration_lock:
        registered = _register_channel(base, session_id, caps)
        if registered is not None:
            _registered_channels[path] = registered[0]
        return registered


def _register_channel(
    base: Path | None, session_id: str | None, caps: tuple[str, ...]
) -> tuple[socket.socket, int | None] | None:
    try:
        from local_operator.secrets.keys import registration_ticket

        ticket = registration_ticket(base)
    except (SecretStoreError, OSError):
        return None
    try:
        connection = _connect(socket_path(base))
    except SecretStoreError:
        return None
    try:
        send_frame(
            connection,
            {
                "version": PROTOCOL_VERSION,
                "op": "register",
                "session_id": session_id,
                "ticket": encode_bytes(ticket),
                "caps": list(caps),
            },
        )
        reply = recv_frame(connection)
    except (OSError, ProtocolError, socket.timeout):
        connection.close()
        return None
    if not reply.get("ok"):
        # **A refusal is not the same as "no store this boot", and it used to be
        # invisible (review round 1, MAJOR-2).** In the hardened tier the broker
        # refuses a registrant with no lineage — the shape a daemon-spawned
        # (launchd, ppid 1) runtime has, §13 — and returning ``None`` without a
        # line made that limit unreportable at every level: the callers' own
        # ``except`` branches never fire because nothing is raised. Name the
        # tier and the broker's own reason once, here, where every caller — the
        # runtime handle and ``register_variable_store_session`` alike — passes
        # through. The reason names the tier for the hardened case; ``key_mode``
        # is the local corroboration, read defensively so logging can never
        # raise out of the registration path.
        from local_operator.secrets.keys import key_mode

        try:
            tier = key_mode(base)
        except Exception:  # noqa: BLE001 — a log line must not break registration
            tier = "unknown"
        logger.warning(
            "the %s-tier secret broker refused to register this session (%s): %s",
            tier,
            reply.get("code", "unknown"),
            reply.get("error", "no reason given"),
        )
        connection.close()
        return None
    # No timeout on the channel afterwards: it is long-lived and mostly idle,
    # and a timeout here would tear down a healthy session's registration.
    connection.settimeout(None)
    pid = reply.get("pid")
    return connection, pid if isinstance(pid, int) else None


def read_notification(connection: socket.socket) -> tuple[str, bytes] | None:
    """Block for one ``retrieved`` notice; ``None`` when the channel closes.

    Deliberately does NOT acknowledge. The broker is blocked on that ack and
    will not reply to the retrieving child until it arrives, so the caller must
    register the value with its redactor FIRST and only then call
    :func:`acknowledge`. Ack-on-read would return the ordering to a race — the
    guarantee §6 asks for is only real when the ack means "I am already
    scrubbing this", not "I have heard of it".
    """
    try:
        frame = recv_frame(connection)
    except (OSError, ProtocolError):
        return None
    if frame.get("event") != "retrieved":
        return None
    name = str(frame.get("name") or "")
    value = decode_bytes(str(frame.get("value") or ""))
    return name, value


def acknowledge(connection: socket.socket) -> None:
    """Tell the broker the value is registered and it may reply to the child."""
    try:
        send_frame(connection, {"ack": True})
    except (OSError, ProtocolError):  # pragma: no cover - session tearing down
        pass


__all__ = [
    "BrokerDenied",
    "BrokerLocked",
    "BrokerRolling",
    "BrokerUnavailable",
    "acknowledge",
    "broker_status",
    "ensure_broker",
    "fetch_master_key",
    "is_running",
    "read_notification",
    "register_session",
    "register_session_channel",
    "rolling_in_progress",
    "retrieve",
    "settle_spawned_broker",
    "spawned_brokers",
    "stop_spawned_broker",
    "unlock",
]
