"""Refuse loopback TCP connections whose peer process belongs to another OS user.

WHY THIS EXISTS. ``lop serve`` binds loopback only (``cli.py``
``_serve_bind_is_loopback_only``, no override), but "loopback" means "any
process on this machine", including processes of OTHER local accounts. A
standalone daemon authenticates no native caller, and ``/v1/static/*`` serves
any readable file unauthenticated to a loopback-accepted connection even in the
desktop-managed posture (``server/utils/static_roots.py``: ``<img>``/``<video>``
cannot carry the bearer). So on a shared Mac or Linux box another user could
read the operator's files through the daemon. This module closes that: the
kernel already knows who owns the CLIENT end of every loopback connection, and
we ask it once per connection, before a single request byte is parsed.

DESIGN (follow-up D, architect design of 2026-11-19, slice 1 = macOS + Linux):

* **Where.** At uvicorn's connection layer, via an HTTP protocol subclass passed
  as ``uvicorn.Config(http=...)``. ``connection_made`` pauses reading, the
  lookup runs on a small dedicated executor (never the event loop: the desktop
  and TUI share it), and the connection is resumed or answered with a raw
  ``403``/``503`` + ``connection: close``. ASGI middleware was rejected: it sees
  ``scope["client"]`` per request, not the connection, which would force a cache
  keyed on ``(ip, port)`` -- unsafe, because a same-user client that closes with
  RST skips TIME_WAIT and a foreign process can rebind that port and inherit
  the verdict. The verdict lives on the connection object and dies with it.
* **Match the full 4-tuple.** The client socket we look for has
  local = our ``peername`` and foreign = our ``sockname``, addresses included.
  Ports alone would admit a foreign process on ``127.0.0.1:X`` while a same-user
  client used ``127.0.0.2:X``. IPv4-mapped IPv6 (``::ffff:a.b.c.d``) is
  normalised to IPv4 on both sides.
* **macOS: libproc.** ``proc_listpids(PROC_UID_ONLY, getuid())`` then each pid's
  socket fds (what ``lsof`` does). A non-root caller CANNOT inspect another
  uid's process (EPERM), so "found in one of my processes" means same user and
  "not found" means another user, root, or already gone -- all refused. The
  ``netstat`` sysctl (``net.inet.tcp.pcblist_n``) is unusable here: measured to
  return only the calling process's sockets. A small LRU of pids that recently
  owned admitted connections is scanned first (the desktop's network helper
  then costs ~0.1 ms instead of a full scan).
* **Linux: ``/proc/net/tcp`` + ``tcp6``.** World-readable, lists every socket
  in the netns regardless of ``hidepid``, and carries the owning uid directly.
  Linux can see foreign owners, so uid 0 (root: ``sudo curl``, root relays) is
  admitted -- root can already read everything this user owns (manager decision
  1, 2026-11-19). The files are opened once at startup and re-read from offset
  0, so a foreign user exhausting fds cannot break the lookup.

POLICY (``LOCAL_OPERATOR_PEER_UID_CHECK`` = ``auto`` (default) | ``on`` | ``off``,
read once per process). The operator's constraint is ZERO user-visible friction:

* ``auto`` enforces on native macOS/Linux and SKIPS, with exactly one WARNING,
  in containers and WSL (relays make uids meaningless there), on unsupported
  platforms (Windows until slice 2), when the mechanism is missing, or when the
  startup self-probe fails. A host where the lookup is meaningless must never
  lock the desktop out.
* ``on`` ignores the container/WSL heuristics (QA in a container). It cannot
  enforce where the mechanism is absent or its self-probe fails; those still
  skip with the warning rather than refuse everything.
* ``off`` disables it, with one INFO line.
* After a passing self-probe, a lookup ERROR or a genuine timeout (no sign of
  progress for the whole budget, or the deadline ceiling) is retried
  (``LOOKUP_ERROR_ATTEMPTS`` in all, a short pause between) and then refuses
  THAT connection with 503 (manager decision 2): a foreign user can induce
  errors (fd/CPU exhaustion), so fail-open per connection would hand them the
  gate. Retrying only delays that fail-closed answer for a transient fault --
  it never admits an unverified peer. A lookup that is visibly walking is not
  on the clock -- see ``LOOKUP_TIMEOUT_S``. Never auto-disabled at runtime; a
  restart re-decides.
* The full scan is BATCHED, like the hint lane: every connection waiting for a
  walk is answered from ONE walk of this uid's processes. A restarted daemon
  has no saved hint pids, so the first connection from an old same-user client
  (the desktop, hours old, past the middle of the ~490 same-uid pids) costs a
  cold walk -- measured 10 ms on a quiet host and 150-1600 ms at load average
  68-82 -- and a ~15-connection reconnect burst after a restart, one walk per
  connection on two workers, put the tail seconds behind the desktop's 2 s
  probe budget and timed it out (live, 2026-12-28). One pass answers the whole
  burst and remembers the pids it matched, so the rest of the burst and every
  later connection are hint-lane hits.
* A connection whose client has already closed by the time the lookup answers
  is closed quietly: a scan of live sockets can only say "not found" for a
  socket that no longer exists, which is not evidence about an OS user, and
  logging it as a refusal reads an aborted fetch as an intruder (20 of the 26
  lines in the live log were exactly that). The gate asks the transport -- see
  ``_peer_gone_probe`` -- and never admits on the answer. A client that IS
  still there but whose socket has no owner row even after the rescan is
  refused with 503 ``peer_uid_unknown``, not 403: attribution can transiently
  miss on a just-opened same-user loopback socket (the desktop's first voice
  press, 2026-12-28) and that miss must stay retryable rather than look like
  a foreign peer. A uid that positively resolves to another user is still a
  hard 403. Nothing is admitted without a positive same-uid match either way.
* The hint pids -- pids that owned an admitted connection -- are saved under
  the config dir's ``cache/`` (``HINTS_STORE_FILENAME``) and loaded by the next
  daemon, so a restart starts warm: the desktop and its helpers reconnect
  within a second of the new process, and a cold walk of ~490 same-uid pids is
  what their first connections would otherwise pay. They are scan candidates
  only (a hit still requires that pid to own this exact four-tuple now).
* Only connections ACCEPTED on a loopback address are checked. Anything else
  (an unsupported bare-uvicorn embed on a LAN address, a Unix socket) passes
  through untouched to the rooted-mode gate in ``static_roots``.

The policy is resolved in a background thread when ``lop serve`` starts (so the
self-probe never delays startup); connections that arrive before it settles
wait for it, paused. The ``--reload`` child resolves it lazily on its first
connection. Applies to standalone and desktop-managed daemons alike.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import ctypes
import errno
import ipaddress
import json
import logging
import os
import select
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from local_operator.atomic_files import atomic_write_text

logger = logging.getLogger("local_operator.server.peer_check")

ENV_VAR = "LOCAL_OPERATOR_PEER_UID_CHECK"

# Per-attempt wait for one lookup: the longest it may go WITHOUT a sign of
# progress -- the whole time since its job got a worker for a mechanism that
# reports none. Waiting for a scan slot (``MAX_PENDING_LOOKUPS``) or queueing
# for one of the 2 full-scan workers is inside the attempt, but waiting for a
# worker is not "no progress": the workers are walking other scans, whose
# ticks feed a queued attempt's clock too (``_AttemptProgress``), so a burst
# wider than the worker pool admits instead of refusing 503. A lane that stops
# walking entirely still times a queued attempt out on this budget.
# Measured on macOS 27.2 with ~530 same-uid pids: a hit is 1-30 ms (fresh
# processes are listed first), a full NOT-FOUND scan -- what every foreign
# connection costs -- 10-25 ms on a quiet host and ~263 ms under load average
# ~49 (agent review round 1, PR #4329; the design's ~50 ms was a quiet-host
# figure). Exceeding it is an ERROR (503), so it must sit well above any
# legitimate wait. Hinted same-user connections do not depend on it: they are
# answered by the hint lane, which a flood of not-found scans cannot fill.
#
# A lookup that is WALKING is not on the clock: a mechanism that reports
# progress (``stoppable`` for the full scan, ``hinted_progress`` for the hint
# lane) resets the budget at every pid and every few descriptors it inspects.
# That is the difference between slow and hung. Measured on the 14-core host
# that refused the desktop (2026-12-27, load average 68-82, 477-552 same-uid
# pids): the same NOT-FOUND scan is 5-93 ms in an idle process and 151-1587 ms
# (median ~1.2 s) with 12 busy Python threads in that process -- the daemon
# runs ~60 threads, several of them runnable, so a healthy scan crosses a 1 s
# wall clock routinely. Its serve-loop stall dump from that window has both
# ``peer-uid-check`` workers inside ``_pid_tcp_pairs`` (walking, not stuck)
# while the desktop's connection was refused with "peer lookup timed out". A
# mechanism that BLOCKS in a syscall stops reporting and is still abandoned
# after this budget; an error is still an error -- only work that is visibly
# moving gets more time.
LOOKUP_TIMEOUT_S = 1.0
# Hard ceiling on one lookup's total wall time, progress or not, so a scan that
# creeps a step per budget still ends and its connection is decided. The worst
# healthy lookup measured on that starved host was ~1.6 s, and a 10.9 s serve
# event-loop stall (load average 82) held the same scan to completion, so this
# is ~2.75x the worst episode seen (30.0 s against that 10.9 s stall).
LOOKUP_DEADLINE_S = 30.0
# Full scans allowed in flight (queued on, or running in, the full-scan
# executor). Past it a connection WAITS for a slot within its attempt budget
# rather than being refused outright, so a same-user burst wider than the cap
# (QA Q1: 100 parallel fresh connections) is admitted, while a flood still
# cannot grow memory or the queue without bound. A slot is held only while its
# job is live: an abandoned (timed-out) job is cancelled if still queued and told
# to stop between pids if running, so abandoned work cannot keep the cap full.
MAX_PENDING_LOOKUPS = 64
# A not-found peer is rescanned once after this pause before refusing: covers
# an fd being passed between processes or an exec in flight (design §4).
NOT_FOUND_RESCAN_S = 0.02
# A lookup ERROR (a fault, or no sign of progress within ``LOOKUP_TIMEOUT_S``)
# says nothing about the peer, so it is retried before failing closed. Live on
# 2026-12-28 (02:04:37, 2.7 s after a serve reload, load average ~90-120): the
# one immediate retry landed inside the same starved window -- a 1 s quiet
# budget each -- and the desktop's first connection after the restart was
# refused 503 instead of being admitted. Three attempts outlast a few seconds
# of startup starvation: when each attempt fails on the quiet budget the chain
# is 3 x LOOKUP_TIMEOUT_S + 2 x ERROR_RETRY_PAUSE_S = 3.04 s. An attempt whose
# lookup keeps ticking instead runs to its LOOKUP_DEADLINE_S ceiling, so that
# 3.04 s is the starvation case, not the bound -- ``PeerGate.check`` states the
# whole-call worst case. The connection is still REFUSED (503) once the
# attempts are spent, so this delays a fail-closed answer for a transient
# fault and never admits a peer the lookup did not attribute.
LOOKUP_ERROR_ATTEMPTS = 3
# Pause between those attempts: long enough to be a different moment than the
# one that starved the previous attempt, short against a 2 s client budget.
ERROR_RETRY_PAUSE_S = 0.02
# Self-probe: the child interpreter gets this long to start and connect (Python
# start-up, not the mechanism), and the lookup itself must answer within
# SELF_PROBE_LOOKUP_BUDGET_S (design §3: 500 ms).
SELF_PROBE_CONNECT_TIMEOUT_S = 10.0
SELF_PROBE_LOOKUP_BUDGET_S = 0.5
# Refusal logging: one line per refusal key (peer uid, "unknown", "error") per
# minute; repeats suppressed inside the interval are counted and reported on
# that key's next line so a burst is never silent.
REFUSAL_LOG_INTERVAL_S = 60.0


def _raw_response(status: str, body: bytes) -> bytes:
    # Raw bytes, not an ASGI response: the refusal happens before uvicorn has
    # parsed a request, and no application code may run for a refused peer.
    # The body is a developer-facing diagnostic (a client of ours never sees
    # it), so it stays English like a log line.
    head = (
        f"HTTP/1.1 {status}\r\ncontent-type: text/plain\r\n"
        f"content-length: {len(body)}\r\nconnection: close\r\n\r\n"
    )
    return head.encode("ascii") + body


_RESPONSE_403 = _raw_response(
    "403 Forbidden", b"refused: the connecting process is not this daemon's OS user"
)
_RESPONSE_503 = _raw_response(
    "503 Service Unavailable", b"peer user check failed; retry the request"
)
# The lookup could not attribute the peer to any uid (the socket has no owner
# row yet). Distinct from a foreign 403 and from a lookup-error 503, and
# retryable: a just-opened same-user socket can be briefly unattributed.
_RESPONSE_503_UNKNOWN = _raw_response(
    "503 Service Unavailable",
    b"peer_uid_unknown: the connecting process could not be attributed to this "
    b"daemon's OS user; retry the request",
)

Address = ipaddress.IPv4Address | ipaddress.IPv6Address
Endpoint = tuple[Address, int]


def normalize_endpoint(host: str, port: int) -> Endpoint:
    """Parse a socket address, mapping ``::ffff:a.b.c.d`` to IPv4.

    A scope suffix (``fe80::1%lo0``) is dropped; loopback addresses carry none.
    """
    addr = ipaddress.ip_address(host.split("%", 1)[0])
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr, int(port)


class PeerLookup(Protocol):
    """Answers "which uid owns the client socket of this connection?".

    ``client`` is the peer's endpoint (our ``peername``), ``server`` ours (our
    ``sockname``). Returns the owning uid, or ``None`` when no visible socket
    matches. Raises on a mechanism fault.
    """

    mechanism: str
    #: Whether uid 0 is admitted. Only a mechanism that can positively see a
    #: root owner can set this (Linux); macOS never sees one.
    admits_root: bool

    def owner_uid(self, client: Endpoint, server: Endpoint) -> int | None: ...

    # Optional, discovered with ``getattr`` so a minimal lookup (Linux, tests)
    # need not provide them:
    #
    # * ``hinted_owner_uids(pairs) -> list[int | None]`` -- a cheap, bounded
    #   check of recently matched owners only, for a BATCH of ``(client,
    #   server)`` pairs answered from ONE walk of those owners (one answer per
    #   pair, in order); ``None`` means "ask the full scan". Run on the gate's
    #   hint lane, outside the full-scan cap. Batched so the lane's cost scales
    #   per pass, not per connection (agent review round 2, R6).
    # * ``stoppable = True`` -- ``owner_uid`` accepts ``should_stop=`` and calls
    #   it between units of work (every pid and file descriptor it inspects),
    #   raising ``LookupAbandoned`` once it returns True, so an abandoned scan
    #   stops; those calls are also the scan's signs of progress.
    # * ``hinted_progress = True`` -- ``hinted_owner_uids`` accepts
    #   ``on_progress=``, called the same way between units of work, so the
    #   gate's budget measures time without progress on the hint lane too.
    # * ``owner_uids(pairs, should_stop=...) -> list[int | None]`` -- resolve a
    #   BATCH of ``(client, server)`` pairs with ONE full walk (one answer per
    #   pair, in order); ``None`` for a pair is "not found", never an error.
    #   Answers a thread of connections arriving together (a reconnect burst
    #   after a restart) for the cost of one walk instead of one each. Run on
    #   the gate's scan lane, one pass at a time. Optional: without it the
    #   gate asks ``owner_uid`` pair by pair from the same pass.


class LookupAbandoned(Exception):
    """A stoppable scan was told to stop because its caller stopped waiting."""


# --------------------------------------------------------------------------
# Linux: /proc/net/tcp{,6}
# --------------------------------------------------------------------------

# Rows of ``/proc/net/tcp`` walked between two ``should_stop`` polls: one
# poll every row would cost the parser a Python call per line, 32 keeps the
# gate's progress budget (``LOOKUP_TIMEOUT_S``) fed on any real table.
_PROC_TICK_ROWS = 32
# TCP states (include/net/tcp_states.h). TIME_WAIT rows report uid 0 because no
# socket owns them any more, and LISTEN rows are never a client end, so both are
# skipped: a TIME_WAIT row must never let the root rule admit a stale tuple.
_PROC_SKIP_STATES = frozenset({"06", "0A"})
# The state column alone is not enough: the kernel prints EVERY timewait
# socket with uid 0 and inode 0, and its state is the timewait SUBSTATE, which is
# 05 (FIN_WAIT2) for an orphaned client that already closed (``get_timewait4_sock``
# in net/ipv4/tcp_ipv4.c; ``tcp_time_wait(sk, TCP_FIN_WAIT2, ...)`` in
# tcp_input.c). A foreign user's connect-send-close would otherwise read as
# root and be admitted (agent review round 1, R1). Inode 0 means no live process
# holds the socket, so such a row is never an owner; with no live row the
# lookup is "not found" and the connection is refused.
_PROC_ORPHAN_INODE = "0"


def parse_proc_net_address(field: str) -> Endpoint:
    """Decode ``/proc/net/tcp`` ``ADDR:PORT`` hex.

    The address is printed as 32-bit words in HOST byte order (one word for
    IPv4, four for IPv6); the port is a plain big-endian number.
    """
    hex_addr, hex_port = field.split(":")
    words = [int(hex_addr[i : i + 8], 16) for i in range(0, len(hex_addr), 8)]
    raw = b"".join(struct.pack("=I", w) for w in words)
    addr: Address
    if len(raw) == 4:
        addr = ipaddress.IPv4Address(raw)
    elif len(raw) == 16:
        addr = ipaddress.IPv6Address(raw)
        if addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
    else:
        raise ValueError(f"unexpected /proc/net/tcp address width: {field!r}")
    return addr, int(hex_port, 16)


def find_uid_in_proc_net(
    text: str,
    client: Endpoint,
    server: Endpoint,
    should_stop: Callable[[], bool] | None = None,
) -> int | None:
    """Return the uid of the row whose local = ``client`` and remote = ``server``.

    ``should_stop`` is polled every ``_PROC_TICK_ROWS`` rows -- progress the
    gate's budget can see -- and abandons the walk once it returns True.
    """
    port_suffix = f":{client[1]:04X}"
    for index, line in enumerate(text.splitlines()[1:]):
        if should_stop is not None and index % _PROC_TICK_ROWS == 0 and should_stop():
            raise LookupAbandoned("peer lookup abandoned by its caller")
        parts = line.split()
        if len(parts) < 10 or not parts[1].endswith(port_suffix):
            continue  # cheap pre-filter on the client port before decoding
        if parts[3] in _PROC_SKIP_STATES or parts[9] == _PROC_ORPHAN_INODE:
            continue
        if (
            parse_proc_net_address(parts[1]) == client
            and parse_proc_net_address(parts[2]) == server
        ):
            return int(parts[7])
    return None


class LinuxProcNetLookup:
    """``/proc/net/tcp`` + ``tcp6`` reader over descriptors opened once."""

    mechanism = "linux-procfs"
    admits_root = True
    stoppable = True

    def __init__(self, paths: tuple[str, ...] = ("/proc/net/tcp", "/proc/net/tcp6")) -> None:
        self._tables: list[tuple[int, threading.Lock]] = []
        for path in paths:
            try:
                fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
            except FileNotFoundError:
                # tcp6 is absent on a host booted with ipv6.disable=1.
                if path.endswith("tcp6"):
                    continue
                raise
            self._tables.append((fd, threading.Lock()))
        if not self._tables:
            raise OSError("no /proc/net/tcp table could be opened")

    @staticmethod
    def _read_all(fd: int) -> str:
        os.lseek(fd, 0, os.SEEK_SET)
        chunks = []
        while True:
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks).decode("ascii", "replace")

    def owner_uid(
        self,
        client: Endpoint,
        server: Endpoint,
        should_stop: Callable[[], bool] | None = None,
    ) -> int | None:
        # Both tables are searched regardless of family: a v4 client socket is
        # listed in ``tcp`` while a v6-mapped one is listed in ``tcp6``.
        for fd, lock in self._tables:
            with lock:  # lseek+read on a shared fd is not thread-safe
                text = self._read_all(fd)
            uid = find_uid_in_proc_net(text, client, server, should_stop)
            if uid is not None:
                return uid
        return None

    def owner_uids(
        self,
        pairs: Sequence[tuple[Endpoint, Endpoint]],
        should_stop: Callable[[], bool] | None = None,
    ) -> list[int | None]:
        """Resolve many pairs from one read of each table (one pass, not one each)."""
        pending = dict.fromkeys(pairs)
        answers: dict[tuple[Endpoint, Endpoint], int] = {}
        for fd, lock in self._tables:
            if not pending:
                break
            with lock:
                text = self._read_all(fd)
            for pair in list(pending):
                uid = find_uid_in_proc_net(text, pair[0], pair[1], should_stop)
                if uid is not None:
                    answers[pair] = uid
                    del pending[pair]
        return [answers.get(pair) for pair in pairs]


# --------------------------------------------------------------------------
# macOS: libproc
# --------------------------------------------------------------------------

# Descriptors of one pid walked between two ``tick`` calls: a tick is a
# ``should_stop`` poll (a Python call plus ``time.monotonic``), and a full scan
# walks thousands of descriptors -- per-fd ticks measured ~2-3 ms of a ~10 ms
# walk at load average 92, every 16th costs ~0.2 ms. That still reports
# progress as the scan walks: a real full scan measured 1648 ticks over 598
# same-uid pids (~28 descriptors per pid, ~2.8 ticks per pid); only fd-heavy
# pids tick dozens of times.
_FD_TICK_STRIDE = 16
_PROC_UID_ONLY = 4
_PROC_PIDLISTFDS = 1
_PROC_PIDFDSOCKETINFO = 3
_PROX_FDTYPE_SOCKET = 2
# ``struct socket_fdinfo`` (<sys/proc_info.h>), measured on macOS 27.2 arm64:
# 792 bytes; ``psi.soi_family`` @184, ``psi.soi_kind`` @256 (SOCKINFO_TCP = 2),
# then the ``in_sockinfo`` that opens ``tcp_sockinfo``: fport @264, lport @268
# (network-order ports in an int), ``insi_vflag`` @288 (1 = v4, 2 = v6), faddr
# @296 and laddr @312 (16-byte ``in6_addr``, or 12 pad bytes + ``in_addr``).
# These are ABI offsets the kernel could move; the startup self-probe resolves a
# real child connection through them, so a drift skips (with a warning) rather
# than refusing everyone.
_SOCKET_FDINFO_SIZE = 792
_OFF_KIND = 256
_OFF_FPORT = 264
_OFF_LPORT = 268
_OFF_VFLAG = 288
_OFF_FADDR = 296
_OFF_LADDR = 312
_SOCKINFO_TCP = 2
_INI_IPV4 = 0x1
_STRUCT_KIND = struct.Struct("<i")
_STRUCT_PORT = struct.Struct("<I")
# Large enough for Electron main + renderers + CLI + TUI + ~25 active session
# processes so routine loopback clients do not evict each other out of the fast
# hint lane into full-process scans.
_HINT_LRU_SIZE = 64
# The hint pids one daemon hands the NEXT one (JSON, under the config dir's
# cache/). A restart is when they are worth most: the new daemon knows no
# owners yet, so an hours-old client (the desktop sits past the middle of ~490
# same-uid pids) would pay a cold walk on its first reconnect -- measured
# 10 ms on a quiet host, 150-1600 ms at load average 68-82. They are scan
# CANDIDATES only: a hit still requires that pid to own this exact four-tuple
# right now, so a stale or reused pid can only fail to match, or match the
# process that really owns the client end.
HINTS_STORE_FILENAME = "peer-check-hints.json"


def _mac_addr(raw: bytes | memoryview, offset: int, vflag: int) -> Address:
    if vflag & _INI_IPV4:
        return ipaddress.IPv4Address(bytes(raw[offset + 12 : offset + 16]))
    addr = ipaddress.IPv6Address(bytes(raw[offset : offset + 16]))
    return addr.ipv4_mapped or addr


class MacLibprocLookup:
    """Scan this uid's own processes' sockets for the client end."""

    mechanism = "macos-libproc"
    admits_root = False
    stoppable = True
    hinted_progress = True

    def __init__(self, hints_store: Path | None = None) -> None:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        self._listpids = lib.proc_listpids
        self._listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
        self._pidinfo = lib.proc_pidinfo
        self._pidinfo.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        self._fdinfo = lib.proc_pidfdinfo
        self._fdinfo.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        # ``os.getuid`` is POSIX-only. The factory only builds this lookup on
        # darwin, but a direct construction elsewhere must fail the way a
        # missing libproc does (AttributeError -> "unsupported" in the
        # factory), and the xplat probe needs to see the guard as a statement.
        if not hasattr(os, "getuid"):
            raise AttributeError("os.getuid is unavailable on this platform")
        self._uid = os.getuid()
        # Pids that recently owned an admitted connection, most recent last.
        # Sound against pid reuse: a reused pid that now belongs to another uid
        # is uninspectable (EPERM), so it can never produce a match.
        self._hints: OrderedDict[int, None] = OrderedDict()
        self._hints_store = hints_store
        self._hints_lock = threading.Lock()
        self._store_lock = threading.Lock()  # serialises the (rare) store writes
        self._local = threading.local()  # per-worker ctypes buffers
        if hints_store is not None:
            # What the previous daemon learned: those clients (the desktop, its
            # helpers, a runtime) are the ones that reconnect right after a
            # restart, when a cold walk of all ~490 same-uid pids is what a
            # loopback connect would pay. Dead/inaccessible pids are filtered on
            # load and pruned back to disk so restarts never carry stale entries.
            loaded, pruned = _load_hint_pids_with_pruned(hints_store, self._uid)
            for pid in loaded:
                self._hints[pid] = None
            if pruned:
                with self._store_lock:
                    _save_hint_pids(hints_store, self._uid, loaded)

    def _buffers(self) -> tuple[Any, Any, memoryview]:
        bufs = getattr(self._local, "bufs", None)
        if bufs is None:
            sbuf = ctypes.create_string_buffer(_SOCKET_FDINFO_SIZE)
            bufs = (
                (ctypes.c_uint32 * 2 * 1024)(),
                sbuf,
                memoryview(sbuf).cast("B"),
            )
            self._local.bufs = bufs
        return bufs

    def _list_pids(self) -> list[int]:
        need = self._listpids(_PROC_UID_ONLY, self._uid, None, 0)
        if need <= 0:
            raise OSError(ctypes.get_errno(), "proc_listpids failed")
        count = need // 4 + 64  # headroom for processes spawned in between
        pids = (ctypes.c_int * count)()
        got = self._listpids(_PROC_UID_ONLY, self._uid, pids, ctypes.sizeof(pids))
        if got <= 0:
            raise OSError(ctypes.get_errno(), "proc_listpids failed")
        return [p for p in pids[: got // 4] if p > 0]

    def _pid_tcp_pairs(
        self,
        pid: int,
        ports: set[tuple[int, int]] | frozenset[tuple[int, int]],
        tick: Callable[[], None] | None = None,
    ) -> Iterator[tuple[Endpoint, Endpoint]]:
        """Yield ``(local, remote)`` of ``pid``'s TCP sockets whose port pair is in ``ports``.

        The port pre-filter runs before any address is decoded, so a pid's
        unrelated sockets cost one ``proc_pidfdinfo`` each and nothing more.
        ``tick`` is called every ``_FD_TICK_STRIDE`` descriptors inspected: that
        is the unit of progress the gate's budget is measured in (a tick per fd
        measured ~2-3 ms of a ~10 ms full scan at load average 92).
        """
        self._local.last_pid_dead = False
        fds, sbuf, sbuf_view = self._buffers()
        while True:
            # Clear errno first: a live process with zero open descriptors
            # returns got == 0 with errno == 0 and must NOT be treated as dead.
            ctypes.set_errno(0)
            got = self._pidinfo(pid, _PROC_PIDLISTFDS, 0, fds, ctypes.sizeof(fds))
            if got <= 0:
                if ctypes.get_errno() in (errno.ESRCH, errno.EPERM):
                    self._local.last_pid_dead = True
                return  # gone, a zombie, or not ours (EPERM)
            if got < ctypes.sizeof(fds):
                break
            fds = (ctypes.c_uint32 * 2 * (len(fds) * 2))()  # table full: grow, re-read
            self._local.bufs = (fds, sbuf, sbuf_view)
        unpack_kind = _STRUCT_KIND.unpack_from
        unpack_port = _STRUCT_PORT.unpack_from
        for k in range(got // 8):
            if tick is not None and k % _FD_TICK_STRIDE == 0:
                tick()
            fd, fdtype = fds[k][0], fds[k][1]
            if fdtype != _PROX_FDTYPE_SOCKET:
                continue
            if (
                self._fdinfo(pid, fd, _PROC_PIDFDSOCKETINFO, sbuf, _SOCKET_FDINFO_SIZE)
                < _SOCKET_FDINFO_SIZE
            ):
                continue
            if unpack_kind(sbuf_view, _OFF_KIND)[0] != _SOCKINFO_TCP:
                continue
            lport = socket.ntohs(unpack_port(sbuf_view, _OFF_LPORT)[0] & 0xFFFF)
            fport = socket.ntohs(unpack_port(sbuf_view, _OFF_FPORT)[0] & 0xFFFF)
            if (lport, fport) not in ports:
                continue
            vflag = sbuf_view[_OFF_VFLAG]
            yield (
                (_mac_addr(sbuf_view, _OFF_LADDR, vflag), lport),
                (_mac_addr(sbuf_view, _OFF_FADDR, vflag), fport),
            )

    def _pid_owns(
        self,
        pid: int,
        client: Endpoint,
        server: Endpoint,
        tick: Callable[[], None] | None = None,
    ) -> bool:
        want = (client, server)
        pairs = self._pid_tcp_pairs(pid, frozenset({(client[1], server[1])}), tick)
        return any(pair == want for pair in pairs)

    def hinted_owner_uids(
        self,
        pairs: Sequence[tuple[Endpoint, Endpoint]],
        on_progress: Callable[[], None] | None = None,
    ) -> list[int | None]:
        """Check only the recently matched pids, for many connections in ONE walk.

        ``None`` for a pair means "not a hint", not "foreign". The walk visits at
        most ``_HINT_LRU_SIZE`` pids once, collects their sockets on the wanted
        port pairs, and answers every pair from that one walk -- so a pass costs
        the same whether it carries one queued connection or hundreds. Without
        the batch, every foreign connection walked all saved pids on its own
        (5.7-23.5 ms each on the review host), and at 300-1000 foreign
        connections/s the one-worker lane fell behind until same-user checks
        waited out the timeout (agent review round 2, R6). The walk stops early
        once every pair is answered, so a same-user-only pass stays short.

        ``on_progress`` is called between units of work (each saved pid and each
        descriptor inspected), like ``should_stop`` on the full scan: the walk is
        progress the gate's budget can see.
        """
        with self._hints_lock:
            hints = list(reversed(self._hints))
        unresolved = set(pairs)
        ports = frozenset((c[1], s[1]) for c, s in unresolved)
        owners: dict[tuple[Endpoint, Endpoint], int] = {}
        dead_hints: list[int] = []
        for pid in hints:
            if not unresolved:
                break
            if on_progress is not None:
                on_progress()
            self._local.last_pid_dead = False
            for pair in self._pid_tcp_pairs(pid, ports, on_progress):
                if pair in unresolved:
                    unresolved.discard(pair)
                    owners[pair] = pid
            if getattr(self._local, "last_pid_dead", False):
                dead_hints.append(pid)
        if dead_hints:
            self._prune_hints(dead_hints)
        for pid in dict.fromkeys(owners.values()):
            self._remember(pid)
        return [self._uid if pair in owners else None for pair in pairs]

    def hinted_owner_uid(self, client: Endpoint, server: Endpoint) -> int | None:
        """One-pair convenience form of :meth:`hinted_owner_uids`."""
        return self.hinted_owner_uids([(client, server)])[0]

    def owner_uid(
        self,
        client: Endpoint,
        server: Endpoint,
        should_stop: Callable[[], bool] | None = None,
    ) -> int | None:
        """One-pair form of :meth:`owner_uids`."""
        return self.owner_uids([(client, server)], should_stop=should_stop)[0]

    def owner_uids(
        self,
        pairs: Sequence[tuple[Endpoint, Endpoint]],
        should_stop: Callable[[], bool] | None = None,
    ) -> list[int | None]:
        """Resolve many connections in ONE walk of this uid's processes.

        The cold burst after a serve restart is the case this exists for: the
        daemon has no saved hint pids yet, so the first connection from an OLD
        same-user process (the desktop, hours old, sits past the middle of
        ~490 same-uid pids) needs a full walk, and one walk per connection on
        two workers put the tail of a ~15-connection reconnect burst seconds
        behind the desktop's 2 s probe budget (measured 10 ms a walk on a quiet
        host, 150-1600 ms at load average 68-82). A pass answers everything
        queued from one walk, exactly as the hint lane does.

        Saved hint pids are walked first (a warm gate answers a same-user pass
        from the first few pids it inspects), every hit is remembered, and the
        walk stops as soon as no pair is left. ``should_stop`` is polled like
        ``owner_uid``'s -- per pid and every ``_FD_TICK_STRIDE`` descriptors --
        and abandons the walk once it returns True.
        """
        unresolved = dict.fromkeys(pairs)
        ports = frozenset((client[1], server[1]) for client, server in unresolved)
        owners: dict[tuple[Endpoint, Endpoint], int] = {}

        def tick() -> None:
            # Every pid and descriptor walked is a sign of progress; a caller
            # that gave up (its budget ran out) says so here, so an abandoned
            # walk frees its worker within one step's cost.
            if should_stop is not None and should_stop():
                raise LookupAbandoned("peer lookup abandoned by its caller")

        def walk(pid: int) -> None:
            for pair in self._pid_tcp_pairs(pid, ports, tick):
                if pair in unresolved:
                    del unresolved[pair]
                    owners[pair] = pid

        with self._hints_lock:
            hint_pids = list(reversed(self._hints))
        dead_hints: list[int] = []
        for pid in hint_pids:
            if not unresolved:
                break
            tick()
            self._local.last_pid_dead = False
            walk(pid)
            if getattr(self._local, "last_pid_dead", False):
                dead_hints.append(pid)
        if dead_hints:
            self._prune_hints(dead_hints)
        if unresolved:
            hinted = set(hint_pids)
            # Defer our own pid (``lop serve`` itself holds 100+ open sockets:
            # SSE streams, listeners, outbound pools) to the very end so normal
            # peer lookups never burn hundreds of ``proc_pidfdinfo`` syscalls on
            # the server's own descriptor table unless nothing else matched.
            self_pid = os.getpid()
            # Prioritize our immediate parent (typically Electron main in
            # desktop-managed mode) before walking all ~500 same-uid pids so a
            # cold restart with empty hints still resolves the desktop in ~0.1 ms.
            # Still requires an exact 4-tuple TCP socket match (zero weakening).
            ppid = os.getppid()
            if ppid > 1 and ppid not in hinted and ppid != self_pid:
                tick()
                walk(ppid)
                hinted.add(ppid)
            if unresolved:
                defer_self = False
                for pid in self._list_pids():
                    if not unresolved:
                        break
                    if pid in hinted:
                        continue
                    if pid == self_pid:
                        defer_self = True
                        continue
                    tick()
                    walk(pid)
                if unresolved and defer_self:
                    tick()
                    walk(self_pid)
        for pid in dict.fromkeys(owners.values()):
            self._remember(pid)
        return [self._uid if pair in owners else None for pair in pairs]

    def _prune_hints(self, dead_pids: Sequence[int]) -> None:
        """Evict dead/inaccessible pids from ``_hints`` and persist outside ``_hints_lock``."""
        if not dead_pids:
            return
        store, snapshot = self._hints_store, None
        with self._hints_lock:
            removed = False
            for pid in dead_pids:
                if pid in self._hints:
                    del self._hints[pid]
                    removed = True
            if removed and store is not None:
                snapshot = list(self._hints)
        if store is not None and snapshot is not None:
            with self._store_lock:
                _save_hint_pids(store, self._uid, snapshot)

    def _remember(self, pid: int) -> None:
        store, snapshot = self._hints_store, None
        with self._hints_lock:
            new = pid not in self._hints
            self._hints.pop(pid, None)
            self._hints[pid] = None
            while len(self._hints) > _HINT_LRU_SIZE:
                self._hints.popitem(last=False)
            if new and store is not None:
                # Only a pid the daemon had not learned yet rewrites the store
                # (a hint hit reorders the same pids on every connection), and
                # the write happens OUTSIDE the lock: the hint lane walks under it.
                snapshot = list(self._hints)
        if store is not None and snapshot is not None:
            with self._store_lock:
                _save_hint_pids(store, self._uid, snapshot)


# --------------------------------------------------------------------------
# Applicability, self-probe and the resolved gate
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GateStatus:
    """What ``/health`` reports: ``mode`` plus a mechanism or a reason."""

    mode: str  # "enforcing" | "skipped" | "disabled"
    mechanism: str | None = None
    reason: str | None = None

    def as_dict(self) -> dict[str, str]:
        out = {"mode": self.mode}
        if self.mechanism:
            out["mechanism"] = self.mechanism
        if self.reason:
            out["reason"] = self.reason
        return out


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read(65536)
    except OSError:
        return None


def detect_environment_skip(
    env: Mapping[str, str],
    *,
    exists: Callable[[str], bool] = os.path.exists,
    read_text: Callable[[str], str | None] = _read_text,
) -> str | None:
    """Return why ``auto`` must skip on this host (container/WSL), else ``None``."""
    for marker in ("/.dockerenv", "/run/.containerenv"):
        if exists(marker):
            return f"container: {marker}"
    if env.get("container"):
        return f"container: container={env['container']}"
    cgroup = read_text("/proc/1/cgroup") or ""
    for word in ("docker", "kubepods", "containerd", "lxc", "libpod"):
        if word in cgroup:
            return f"container: /proc/1/cgroup names {word}"
    for var in ("WSL_DISTRO_NAME", "WSL_INTEROP"):
        if env.get(var):
            return f"wsl: {var} is set"
    if "microsoft" in (read_text("/proc/sys/kernel/osrelease") or "").lower():
        return "wsl: kernel osrelease names microsoft"
    return None


def _default_hints_store() -> Path | None:
    """Where the hint pids outlive one daemon process, or None to keep them in memory.

    Under the config dir (``~/.local-operator`` unless overridden) so an
    isolated HOME/config keeps its own file. Never a failure: an unwritable or
    unreadable store costs a cold walk, nothing else.
    """
    try:
        from local_operator.paths import config_dir

        return config_dir() / "cache" / HINTS_STORE_FILENAME
    except Exception:  # noqa: BLE001 -- best effort by design
        return None


def _pid_is_live_for_uid(pid: int) -> bool:
    """Whether ``pid`` is alive and inspectable by this user on macOS.

    Restricted to ``sys.platform == "darwin"`` because ``os.kill(pid, 0)``
    terminates processes on Windows. On macOS, ``os.kill(pid, 0)`` raises
    ``ProcessLookupError`` (ESRCH) for dead pids and ``PermissionError``
    (EPERM) for pids owned by another OS user -- neither can ever match in
    :class:`MacLibprocLookup`.
    """
    if sys.platform != "darwin" or not hasattr(os, "kill"):
        return True
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    except OSError:
        return True
    return True


def _load_hint_pids_with_pruned(path: Path, uid: int) -> tuple[list[int], bool]:
    """Load valid hint pids, pruning dead/inaccessible ones on darwin.

    Returns ``(live_pids, pruned)`` where ``pruned`` is True when at least one
    dead/inaccessible pid was dropped from the persisted list.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], False
    if not isinstance(payload, dict) or payload.get("uid") != uid:
        return [], False
    pids = payload.get("pids")
    if not isinstance(pids, list):
        return [], False
    valid = [pid for pid in pids if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0]
    deduped = list(dict.fromkeys(valid))[-_HINT_LRU_SIZE:]
    live = [pid for pid in deduped if _pid_is_live_for_uid(pid)]
    return live, len(live) < len(deduped)


def _load_hint_pids(path: Path, uid: int) -> list[int]:
    """Hint pids a previous run remembered; [] when absent, corrupt or another uid's."""
    return _load_hint_pids_with_pruned(path, uid)[0]


def _save_hint_pids(path: Path, uid: int, pids: Sequence[int]) -> None:
    """Replace the store with one house atomic write (private temp, O_EXCL, rename)."""
    payload = json.dumps({"version": 1, "uid": uid, "pids": list(pids)})
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        atomic_write_text(path, payload, mode=0o600, hidden=True)
    except OSError:
        pass  # a cache that cannot be written costs a cold walk, never a failure


def default_lookup_factory(platform: str = sys.platform) -> PeerLookup:
    """Build the native mechanism, or raise ``LookupError`` naming why not."""
    if platform == "darwin":
        try:
            return MacLibprocLookup(hints_store=_default_hints_store())
        except (OSError, AttributeError) as exc:
            raise LookupError(f"unsupported: libproc unavailable ({exc})") from exc
    if platform.startswith("linux"):
        try:
            return LinuxProcNetLookup()
        except OSError as exc:
            raise LookupError(f"unsupported: /proc/net/tcp unreadable ({exc})") from exc
    name = "windows" if platform.startswith("win") else platform
    raise LookupError(f"unsupported: {name}")


def self_probe(lookup: PeerLookup) -> str | None:
    """Resolve a real CHILD process's loopback connection; ``None`` means pass.

    A child, not an in-process socket, because what must hold is that sockets
    in OTHER processes of ours are visible (a sandbox could hide them) and that
    the macOS struct offsets still decode a real connection. A negative control
    follows: a tuple nobody owns must NOT resolve, or the mechanism would be
    admitting everything.
    """
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    child: subprocess.Popen[bytes] | None = None
    conn: socket.socket | None = None
    try:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        srv.settimeout(SELF_PROBE_CONNECT_TIMEOUT_S)
        port = srv.getsockname()[1]
        # -I -S: isolated, no site import -- the child only needs ``socket``,
        # and skipping site keeps its start-up to tens of milliseconds.
        code = (
            f"import socket,sys;s=socket.create_connection(('127.0.0.1',{port}));sys.stdin.read()"
        )
        child = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", code],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        conn, peer = srv.accept()
        client = normalize_endpoint(peer[0], peer[1])
        server = normalize_endpoint(*conn.getsockname()[:2])
        started = time.monotonic()
        uid = lookup.owner_uid(client, server)
        elapsed = time.monotonic() - started
        if uid != os.getuid():
            return f"self-probe: child connection resolved to uid {uid}, expected {os.getuid()}"
        if elapsed > SELF_PROBE_LOOKUP_BUDGET_S:
            budget_ms = SELF_PROBE_LOOKUP_BUDGET_S * 1000
            return f"self-probe: lookup took {elapsed * 1000:.0f} ms (budget {budget_ms:.0f} ms)"
        # Port 0 is never a real client port, so this tuple has no owner.
        if lookup.owner_uid((client[0], 0), server) is not None:
            return "self-probe: an unowned tuple resolved to an owner"
        return None
    except Exception as exc:  # noqa: BLE001 -- any probe fault means "do not enforce"
        return f"self-probe: {type(exc).__name__}: {exc}"
    finally:
        if conn is not None:
            conn.close()
        srv.close()
        if child is not None:
            try:
                if child.stdin is not None:
                    child.stdin.close()
                child.wait(timeout=5)
            except Exception:  # noqa: BLE001
                child.kill()
                child.wait()


@dataclass(frozen=True)
class Decision:
    admit: bool
    response: bytes = b""


class _Progress:
    """The last sign of life from a lookup worker.

    A lookup that is walking its pids and descriptors is slow on a CPU-starved
    host but healthy (see ``LOOKUP_TIMEOUT_S``): the gate's budget is the time
    since the last tick, not the total wall time. A mechanism that blocks in a
    syscall stops ticking and still times out within that budget.
    """

    __slots__ = ("_last",)

    def __init__(self) -> None:
        self._last = time.monotonic()

    def tick(self) -> None:
        self._last = time.monotonic()

    def last_tick(self) -> float:
        return self._last

    def quiet_s(self) -> float:
        return time.monotonic() - self._last


class _QueuedScan(NamedTuple):
    """One pair queued for the next full-scan pass: its endpoints and its slot."""

    pair: tuple[Endpoint, Endpoint]
    future: asyncio.Future[Any]
    progress: "_AttemptProgress"
    slots: asyncio.Semaphore
    peer_gone: Callable[[], bool] | None = None


class _AttemptProgress:
    """One full-scan attempt's clock: the lane's ticks while queued, its pass's once started.

    A full-scan attempt is one pair queued for a scan PASS -- the batched walk
    that answers every waiting connection from ONE walk of this uid's processes
    (``PeerGate._start_scan_pass``). Its budget has two phases (see
    ``LOOKUP_TIMEOUT_S``). While QUEUED for the next pass, waiting is not "no
    progress": a running pass is walking, and its ticks (``lane``) are the lane
    moving, so the quiet time runs from the later of this attempt's submit and
    the lane's last tick. Once its pass starts (``start()``) it shares that
    pass's own ticks: one walk, one clock -- a walk that blocks in a syscall is
    abandoned on the budget, a walk that is visibly walking gets the time it
    needs.
    """

    __slots__ = ("_lane", "_own", "_submitted")

    def __init__(self, lane: _Progress) -> None:
        self._lane = lane
        self._own: _Progress | None = None
        self._submitted = time.monotonic()

    def start(self, own: _Progress) -> None:
        """The pair is in the pass that just began: queued time is over."""
        self._own = own
        self._lane.tick()  # a pass started: the lane moved for pairs behind it

    def quiet_s(self) -> float:
        if self._own is not None:
            return self._own.quiet_s()
        # Queued: the lane walking is the sign of life, but never count time
        # from before this attempt was submitted (an idle lane is not a stall).
        return time.monotonic() - max(self._submitted, self._lane.last_tick())


class PeerGate:
    """The resolved policy for this process: a status and, when enforcing, a lookup."""

    def __init__(self, status: GateStatus, lookup: PeerLookup | None = None) -> None:
        self.status = status
        self.lookup = lookup
        # -1 matches no real uid. A PeerGate on a non-POSIX platform is only
        # ever built unenforced (the factory reports "unsupported"), so this
        # value is never compared there; the guard is a statement rather than
        # a ternary so the xplat static probe can see it.
        self._uid = -1
        if hasattr(os, "getuid"):
            self._uid = os.getuid()
        # Two lanes (agent review round 1, R2): every foreign connection costs a
        # full NOT-FOUND scan, so if hinted same-user connections queued behind
        # those scans, a modest foreign connection rate would 503 the desktop.
        # The hint lane answers repeat same-user owners from a bounded pid list
        # on its own worker, ahead of and outside the full-scan cap and queue.
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._hint_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._executor_lock = threading.Lock()
        # Full-scan slots, bound to the loop that created them (one in
        # production; tests drive the same gate from several asyncio.run loops).
        self._slots: asyncio.Semaphore | None = None
        self._slots_loop: asyncio.AbstractEventLoop | None = None
        # Hint-lane batching (agent review round 2, R6): connections waiting
        # for the NEXT pass, and whether a pass is running. Touched only on the
        # event loop thread, and re-bound when the loop changes (as the slots).
        self._hint_queue: list[
            tuple[tuple[Endpoint, Endpoint], asyncio.Future[Any], Callable[[], bool] | None]
        ] = []
        self._hint_pass_running = False
        self._hint_loop: asyncio.AbstractEventLoop | None = None
        # Ticked by the lane's passes, so a waiter's budget is time without a
        # walk rather than total time (one worker serves every pass).
        self._hint_progress = _Progress()
        # Full-scan lane, batched the same way: pairs waiting for the NEXT pass,
        # and whether a pass is running. Touched only on the event loop thread,
        # and re-bound when the loop changes (as the hint queue).
        self._scan_queue: list[_QueuedScan] = []
        self._scan_pass_running = False
        self._scan_pass_scheduled = False
        self._scan_loop: asyncio.AbstractEventLoop | None = None
        # Ticked by every running pass as it walks and when it starts: the sign
        # of life a pair QUEUED for the next pass waits on (``_AttemptProgress``).
        self._scan_progress = _Progress()
        self._live_full_scans = 0  # pairs queued in, or being answered by, a pass
        self._last_logged: dict[str, float] = {}
        # Repeats suppressed by the per-key interval above, reported on that
        # key's next line instead of being dropped.
        self._suppressed_refusals: dict[str, int] = {}
        self._last_error = ""
        self._last_error_attempts = 0

    @property
    def enforcing(self) -> bool:
        return self.status.mode == "enforcing" and self.lookup is not None

    def _executors(
        self,
    ) -> tuple[concurrent.futures.ThreadPoolExecutor, concurrent.futures.ThreadPoolExecutor]:
        with self._executor_lock:
            if self._executor is None or self._hint_executor is None:
                from local_operator.server.serve_qos import prioritize_worker_thread

                # Dedicated, so a connection flood cannot starve the app's own
                # default executor (design "Thread pool pressure"). Promoted to
                # user-initiated QoS in ``lop serve`` so admission checks do
                # not invert GIL priority behind batch workloads on macOS.
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=2,
                    thread_name_prefix="peer-uid-check",
                    initializer=prioritize_worker_thread,
                )
                self._hint_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="peer-uid-hint",
                    initializer=prioritize_worker_thread,
                )
            return self._executor, self._hint_executor

    def _slots_for(self, loop: asyncio.AbstractEventLoop) -> asyncio.Semaphore:
        if self._slots is None or self._slots_loop is not loop:
            self._slots = asyncio.Semaphore(MAX_PENDING_LOOKUPS)
            self._slots_loop = loop
        return self._slots

    async def _hinted(
        self,
        client: Endpoint,
        server: Endpoint,
        *,
        peer_gone: Callable[[], bool] | None = None,
    ) -> int | None:
        """The hint lane: a same-user uid, or ``None`` to fall through to a full scan.

        Never an error: any fault or timeout here just means "ask the full scan",
        which re-checks the hints anyway, so the lane can only make admission
        faster, never refuse.

        Batched (agent review round 2, R6). Every connection, foreign ones
        included, passes through this lane, so one hint walk per connection let
        a foreign flood outrun the single worker and starve same-user checks. A
        connection instead joins the queue for the next PASS; each pass takes
        everything queued, walks the saved pids once and answers them all. Why
        same-user latency stays well under ``LOOKUP_TIMEOUT_S`` under any flood
        rate: a waiter waits for at most the remainder of the running pass plus
        its own pass, and a pass costs one walk of <= ``_HINT_LRU_SIZE`` pids
        (tens of ms) plus a set lookup per queued pair -- the arrival rate only
        changes how many pairs share a pass, not how many walks a waiter sits
        behind. The queue holds only connections still awaiting their check.
        Like the full scan, the wait is progress-aware: passes tick
        ``self._hint_progress`` as they walk (``hinted_progress`` on the
        lookup), so a CPU-starved host slows a walk without turning it into a
        timeout, while a lane that stops walking still times out and falls
        through to the full scan.
        """
        batch = getattr(self.lookup, "hinted_owner_uids", None)
        if batch is None:
            return None
        loop = asyncio.get_running_loop()
        if self._hint_loop is not loop:
            # A new loop (tests); a pass from a closed loop can never report.
            self._hint_loop, self._hint_queue, self._hint_pass_running = loop, [], False
        fut: asyncio.Future[Any] = loop.create_future()
        self._hint_queue.append(((client, server), fut, peer_gone))
        if not self._hint_pass_running:
            self._start_hint_pass(loop, batch)
        try:
            uid = await self._await_lookup(fut, self._hint_progress)
        except asyncio.CancelledError:
            fut.cancel()
            raise
        except Exception:  # noqa: BLE001 -- fall through to the full scan
            fut.cancel()
            return None
        return uid if uid == self._uid else None

    async def _await_lookup(
        self, fut: asyncio.Future[Any], progress: _Progress | _AttemptProgress
    ) -> Any:
        """Wait for ``fut`` while ``progress`` ticks; ``TimeoutError`` when it stops.

        ``LOOKUP_TIMEOUT_S`` bounds the time since the last sign of progress and
        ``LOOKUP_DEADLINE_S`` the total: a lookup that is walking gets the time
        it needs, a blocked one is abandoned on time. ``fut`` is never cancelled
        here -- the caller drops it (queued work is filtered on done futures).
        """
        started = time.monotonic()
        while True:
            if fut.done():  # a completed lookup wins, stall or not
                return fut.result()
            budget = min(
                LOOKUP_TIMEOUT_S - progress.quiet_s(),
                LOOKUP_DEADLINE_S - (time.monotonic() - started),
            )
            if budget <= 0:
                raise TimeoutError("peer lookup timed out")
            await asyncio.wait({fut}, timeout=budget)

    def _start_hint_pass(self, loop: asyncio.AbstractEventLoop, batch: Callable[..., Any]) -> None:
        """Hand every still-waiting queued pair to ONE hint pass (loop thread only)."""
        queued, self._hint_queue = self._hint_queue, []
        # A waiter that timed out, was cancelled, or whose peer already closed
        # is dropped before walking any hint pids.
        live: list[tuple[tuple[Endpoint, Endpoint], asyncio.Future[Any]]] = []
        for pair, f, peer_gone in queued:
            if f.done():
                continue
            if peer_gone is not None and peer_gone():
                f.set_result(None)
                continue
            live.append((pair, f))
        if not live:
            self._hint_pass_running = False
            return
        self._hint_pass_running = True
        self._hint_progress.tick()  # handed to the worker: the lane is moving
        _, hint_executor = self._executors()
        pairs = [pair for pair, _ in live]
        if getattr(self.lookup, "hinted_progress", False):
            tick = self._hint_progress.tick
            cf = hint_executor.submit(lambda: batch(pairs, on_progress=tick))
        else:
            cf = hint_executor.submit(batch, pairs)

        def _done(_cf: concurrent.futures.Future[Any]) -> None:
            try:  # worker thread: hop back onto the loop
                loop.call_soon_threadsafe(self._finish_hint_pass, loop, batch, live, cf)
            except RuntimeError:
                pass  # loop closed (shutdown): nobody is waiting

        cf.add_done_callback(_done)

    def _finish_hint_pass(
        self,
        loop: asyncio.AbstractEventLoop,
        batch: Callable[..., Any],
        live: list[tuple[tuple[Endpoint, Endpoint], asyncio.Future[Any]]],
        cf: concurrent.futures.Future[Any],
    ) -> None:
        try:
            results = list(cf.result())
            if len(results) != len(live):
                raise ValueError("hint batch answered the wrong number of pairs")
        except Exception:  # noqa: BLE001 -- a faulty pass means "ask the full scan"
            results = [None] * len(live)
        for (_, f), uid in zip(live, results):
            if not f.done():
                f.set_result(uid)
        if self._hint_loop is loop:
            self._start_hint_pass(loop, batch)  # whatever queued during this pass

    def _scan_batch(
        self,
        pairs: Sequence[tuple[Endpoint, Endpoint]],
        should_stop: Callable[[], bool],
    ) -> list[int | None]:
        """One full-scan pass over ``pairs``, on the lane's worker thread.

        A lookup that offers ``owner_uids`` walks its processes ONCE for the
        whole batch. One that does not is asked pair by pair from this same
        pass, and the pass still stops between pairs once every waiter has gone.
        """
        lookup = self.lookup
        assert lookup is not None
        batch = getattr(lookup, "owner_uids", None)
        if batch is not None:
            return list(batch(pairs, should_stop=should_stop))
        stoppable = getattr(lookup, "stoppable", False)
        # ``should_stop=`` is the documented kwarg of a ``stoppable`` lookup's
        # ``owner_uid`` (see PeerLookup), not part of the two-arg protocol
        # signature that non-stoppable lookups and test doubles implement.
        owner_uid: Callable[..., int | None] = lookup.owner_uid
        answers: list[int | None] = []
        for client, server in pairs:
            if should_stop():
                raise LookupAbandoned("peer lookup abandoned by its caller")
            if stoppable:
                answers.append(owner_uid(client, server, should_stop=should_stop))
            else:
                answers.append(owner_uid(client, server))
        return answers

    def _schedule_scan_pass(self, loop: asyncio.AbstractEventLoop) -> None:
        """Start a pass once the loop has drained the checks already awake for it.

        ``call_soon`` matters: a reconnect burst's connections are accepted in
        the same loop iteration, and every check that is already awake must
        join the SAME pass (one walk) instead of each opening its own.
        """
        if self._scan_pass_running or self._scan_pass_scheduled:
            return
        self._scan_pass_scheduled = True
        loop.call_soon(self._start_scan_pass, loop)

    def _start_scan_pass(self, loop: asyncio.AbstractEventLoop) -> None:
        """Hand every still-waiting queued pair to ONE full-scan pass (loop thread only).

        A pass costs one walk of this uid's processes whatever it carries, so a
        reconnect burst after a serve restart (cold hints: every connection from
        an old process needs a walk) is answered by one walk instead of one per
        connection on the two workers. A connection that arrives while a pass is
        running waits for the NEXT pass -- whose walk the running pass's ticks
        keep alive (``_AttemptProgress``).
        """
        self._scan_pass_scheduled = False
        queued, self._scan_queue = self._scan_queue, []
        live: list[_QueuedScan] = []
        for scan in queued:
            if scan.future.done():
                # Gave up (timed out or cancelled) before any pass took it.
                self._live_full_scans -= 1
                scan.slots.release()
            elif scan.peer_gone is not None and scan.peer_gone():
                # Client closed while queued for the next pass: drop it and
                # release its slot immediately without including it in owner_uids.
                scan.future.set_result((True, None))
                self._live_full_scans -= 1
                scan.slots.release()
            else:
                live.append(scan)
        if not live:
            self._scan_pass_running = False
            return
        self._scan_pass_running = True
        self._scan_progress.tick()  # handed to a worker: the lane is moving
        pass_progress = _Progress()
        for scan in live:
            scan.progress.start(pass_progress)
        pairs = [scan.pair for scan in live]

        def should_stop() -> bool:
            # Abandoned only once EVERY waiter has gone: a pass that some
            # waiters left still walks for the rest, and its ticks are progress
            # for the pairs queued for the next pass too.
            if not any(not scan.future.done() for scan in live):
                return True
            self._scan_progress.tick()
            pass_progress.tick()
            return False

        executor, _ = self._executors()
        try:
            cf = executor.submit(self._scan_batch, pairs, should_stop)
        except BaseException:
            # No worker (interpreter shutting down): fail closed, do not strand
            # the pairs holding their slots.
            self._live_full_scans -= len(live)
            self._scan_pass_running = False
            for scan in live:
                if not scan.future.done():
                    scan.future.set_result((False, None))
                scan.slots.release()
            raise

        def _done(_cf: concurrent.futures.Future[Any]) -> None:
            # Runs on the worker thread. Read the outcome: an abandoned pass
            # raises LookupAbandoned and nobody else will look at this future,
            # so leaving it unread logs "Future exception was never retrieved".
            if not _cf.cancelled():
                _cf.exception()
            try:  # worker thread: hop back onto the loop
                loop.call_soon_threadsafe(self._finish_scan_pass, loop, live, _cf)
            except RuntimeError:
                pass  # loop closed (shutdown): nobody left to admit

        cf.add_done_callback(_done)

    def _finish_scan_pass(
        self,
        loop: asyncio.AbstractEventLoop,
        live: list[_QueuedScan],
        cf: concurrent.futures.Future[Any],
    ) -> None:
        try:
            results: list[int | None] | None = list(cf.result())
            if len(results) != len(live):
                raise ValueError("full-scan batch answered the wrong number of pairs")
        except LookupAbandoned:
            # Our own stop: every waiter already gave up, and each recorded why
            # (a timeout); overwriting that here would hide it.
            results = None
        except Exception as exc:  # noqa: BLE001 -- a faulty pass is ERROR for every pair in it
            results = None
            self._last_error = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        for index, scan in enumerate(live):
            if not scan.future.done():
                scan.future.set_result(
                    (True, results[index]) if results is not None else (False, None)
                )
            self._live_full_scans -= 1
            scan.slots.release()  # a pair's slot returns when its pass has ended
        if self._scan_loop is loop:
            self._scan_pass_running = False  # this pass is over: the lane is free
            self._schedule_scan_pass(loop)  # whatever queued during this pass

    async def _attempt(
        self,
        client: Endpoint,
        server: Endpoint,
        *,
        peer_gone: Callable[[], bool] | None = None,
    ) -> tuple[bool, int | None]:
        """One full lookup; ``(ok, uid)`` where ``ok`` is False on ERROR/timeout.

        The attempt JOINS the next full-scan pass: one walk answers every
        connection waiting for one. A slot (``MAX_PENDING_LOOKUPS``) is held
        from the join until the pass that carried the pair has ended, so a
        burst wider than the cap waits for a slot inside ``LOOKUP_TIMEOUT_S``
        rather than being refused. The wait is bounded by the time without a
        sign of progress (``_AttemptProgress``: the lane's ticks while queued,
        the pass's own once it started) with ``LOOKUP_DEADLINE_S`` as the total
        ceiling. On timeout the pair is dropped from its pass (or its pass is
        told to stop once no waiter is left) and its slot returns only when
        that pass has really ended.
        """
        assert self.lookup is not None
        if peer_gone is not None and peer_gone():
            return True, None
        loop = asyncio.get_running_loop()
        slots = self._slots_for(loop)
        try:
            await asyncio.wait_for(slots.acquire(), LOOKUP_TIMEOUT_S)
        except TimeoutError:
            self._last_error = "timed out waiting for a peer lookup slot"
            return False, None
        if peer_gone is not None and peer_gone():
            slots.release()
            return True, None
        if self._scan_loop is not loop:
            # A new loop (tests); a pass from a closed loop can never report.
            self._scan_loop, self._scan_queue = loop, []
            self._scan_pass_running = self._scan_pass_scheduled = False
        progress = _AttemptProgress(self._scan_progress)
        fut: asyncio.Future[Any] = loop.create_future()
        self._scan_queue.append(_QueuedScan((client, server), fut, progress, slots, peer_gone))
        self._live_full_scans += 1
        self._schedule_scan_pass(loop)
        try:
            ok, uid = await self._await_lookup(fut, progress)
            return bool(ok), uid
        except asyncio.CancelledError:
            fut.cancel()
            raise
        except Exception as exc:  # noqa: BLE001 -- a fault is ERROR, decided by the caller
            fut.cancel()
            if isinstance(exc, TimeoutError):
                self._last_error = "peer lookup timed out"
            else:
                self._last_error = (
                    f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                )
            return False, None

    def _refuse_on_error(self) -> Decision:
        self._log_refusal(
            "error", f"lookup error after {self._last_error_attempts} attempts: {self._last_error}"
        )
        return Decision(False, _RESPONSE_503)

    def _admits(self, uid: int | None) -> bool:
        if uid is None:
            return False
        if uid == self._uid:
            return True
        return uid == 0 and self.lookup is not None and self.lookup.admits_root

    async def _scan_with_retries(
        self,
        client: Endpoint,
        server: Endpoint,
        *,
        peer_gone: Callable[[], bool] | None = None,
    ) -> tuple[bool, int | None, bool]:
        """One lookup, retried on ERROR (``LOOKUP_ERROR_ATTEMPTS``), fail-closed.

        An error is not evidence about the peer: a fault or a starved budget is
        retried after ``ERROR_RETRY_PAUSE_S``. Every attempt is still bounded
        and the caller still refuses 503 when they are spent -- retrying never
        admits a peer the lookup did not attribute.

        Returns ``(ok, uid, peer_was_gone)``. When the client has already closed
        its end (``peer_gone()``), stop immediately instead of queueing dead
        sockets into ``_scan_queue`` or holding ``MAX_PENDING_LOOKUPS`` slots.
        """
        attempts = 0
        while True:
            if peer_gone is not None and peer_gone():
                return False, None, True
            attempts += 1
            ok, uid = await self._attempt(client, server, peer_gone=peer_gone)
            if ok:
                return True, uid, False
            if peer_gone is not None and peer_gone():
                return False, None, True
            if attempts >= LOOKUP_ERROR_ATTEMPTS:
                self._last_error_attempts = attempts
                return False, None, False
            await asyncio.sleep(ERROR_RETRY_PAUSE_S)
            if peer_gone is not None and peer_gone():
                return False, None, True

    async def check(
        self,
        client: Endpoint,
        server: Endpoint,
        *,
        peer_gone: Callable[[], bool] | None = None,
        peer_eof: Callable[[], bool] | None = None,
    ) -> Decision:
        """Admit, refuse (403) or fail closed/retryably (503) one loopback connection.

        A positively resolved foreign uid gets 403. An owner the lookup
        cannot attribute (``None`` even after the rescan, on a connection
        whose client is still there) gets 503 ``peer_uid_unknown``: the miss
        may be transient on a just-opened same-user socket, so it must stay
        distinguishable and retryable. Neither outcome admits.

        ``LOOKUP_DEADLINE_S`` caps each lookup, not this whole call. A
        connection's worst case, for a mechanism that keeps ticking without
        ever answering: the hint lane (up to 30 s) + ``LOOKUP_ERROR_ATTEMPTS``
        attempts, each up to ``LOOKUP_TIMEOUT_S`` waiting for a slot plus the
        30 s ceiling (3 x 31 s) + ``NOT_FOUND_RESCAN_S`` + as many attempts again
        for the not-found rescan (3 x 31 s): ~216 s, and it holds one of the
        ``MAX_PENDING_LOOKUPS`` slots meanwhile (only a burst wider than that
        cap waits on a slot). The ordinary error path -- every attempt dying on
        the quiet budget -- is 3.04 s per chain.

        ``peer_gone``, when given, answers "has the client's end of this
        connection already closed?". A client that closed while the lookup was
        waiting can only be "not found" -- a scan of live sockets has no row
        for a socket that no longer exists -- and that is not evidence about an
        OS user. The connection is then closed with no response, no rescan and
        no refusal line; it is never admitted (``Decision.admit`` stays False).

        ``peer_eof``, when given, answers "has the kernel already observed a
        peer FIN/EOF on this socket, even if unread request bytes remain in the
        receive buffer?" (where ``MSG_PEEK`` sees the buffered byte instead of
        ``b""``). Checked STRICTLY AFTER a full-scan miss (never pre-lookup),
        so a legitimate same-UID client that half-closes via
        ``shutdown(SHUT_WR)`` still resolves and is admitted, while an aborted
        client that closed after writing its request closes quietly without
        wasting rescans or logging a bogus 503 ``peer_uid_unknown``. Like
        ``peer_gone``, it never admits.
        """
        if not self.enforcing:
            return Decision(True)
        # Fail-closed early exit: an already-closed client cannot be admitted
        # and must not trigger hint walks or a 500-PID full scan.
        if peer_gone is not None and peer_gone():
            return Decision(False)
        if await self._hinted(client, server, peer_gone=peer_gone) is not None:
            return Decision(True)
        if peer_gone is not None and peer_gone():
            return Decision(False)
        ok, uid, gone = await self._scan_with_retries(client, server, peer_gone=peer_gone)
        if gone:
            return Decision(False)
        if ok and uid is None:
            # Post-miss only: client socket is unattributed AND peer FIN/EOF is
            # already buffered (e.g. client wrote GET then called close() while
            # reading was paused). Close quietly instead of burning 2 full PID
            # rescans and emitting a bogus 503 peer_uid_unknown.
            if (peer_gone is not None and peer_gone()) or (peer_eof is not None and peer_eof()):
                return Decision(False)
            # Not found on first pass: an fd being passed, an exec in flight, or
            # transient socket-table visibility under heavy host load. Bound to
            # 2 rescans (0.02 s, then 0.08 s) before answering retryable 503
            # ``peer_uid_unknown``; exits immediately on match, foreign uid,
            # lookup error, or closed peer.
            for pause_s in (NOT_FOUND_RESCAN_S, NOT_FOUND_RESCAN_S * 4):
                await asyncio.sleep(pause_s)
                if (peer_gone is not None and peer_gone()) or (peer_eof is not None and peer_eof()):
                    return Decision(False)  # it closed during the rescan pause
                ok, uid, gone = await self._scan_with_retries(client, server, peer_gone=peer_gone)
                if gone:
                    return Decision(False)
                if not ok or uid is not None:
                    break
                if (peer_gone is not None and peer_gone()) or (peer_eof is not None and peer_eof()):
                    return Decision(False)  # it closed during the rescan
        if not ok:
            return self._refuse_on_error()
        if self._admits(uid):
            return Decision(True)
        if uid is None:
            self._log_refusal(
                "unknown",
                f"client {client[0]}:{client[1]} is not owned by uid {self._uid} "
                "(peer_uid_unknown; answered 503, retryable)",
            )
            return Decision(False, _RESPONSE_503_UNKNOWN)
        self._log_refusal(str(uid), f"client {client[0]}:{client[1]} is owned by uid {uid}")
        return Decision(False, _RESPONSE_403)

    def _log_refusal(self, key: str, detail: str) -> None:
        now = time.monotonic()
        last = self._last_logged.get(key)
        if last is not None and now - last < REFUSAL_LOG_INTERVAL_S:
            self._suppressed_refusals[key] = self._suppressed_refusals.get(key, 0) + 1
            return
        suppressed = self._suppressed_refusals.pop(key, 0)
        self._last_logged[key] = now
        repeats = (
            f"; {suppressed} repeat{'s' if suppressed != 1 else ''} suppressed since the last line"
            if suppressed
            else ""
        )
        logger.warning(
            "peer-uid check: refused a loopback connection (%s)%s; "
            "set %s=off if this is a client you trust",
            detail,
            repeats,
            ENV_VAR,
        )


def resolve_gate(
    env: Mapping[str, str] | None = None,
    *,
    lookup_factory: Callable[[], PeerLookup] = default_lookup_factory,
    detect_skip: Callable[[Mapping[str, str]], str | None] = detect_environment_skip,
    probe: Callable[[PeerLookup], str | None] = self_probe,
) -> PeerGate:
    """Decide this process's policy and log the ONE notice about it."""
    env = os.environ if env is None else env
    raw = (env.get(ENV_VAR) or "auto").strip().lower()
    note = ""
    if raw not in ("auto", "on", "off"):
        note = f" (ignored unrecognised {ENV_VAR}={raw!r}; using auto)"
        raw = "auto"
    if raw == "off":
        logger.info("peer-uid check: disabled by %s=off", ENV_VAR)
        return PeerGate(GateStatus("disabled", reason=f"{ENV_VAR}=off"))

    def _skip(reason: str) -> PeerGate:
        logger.warning(
            "peer-uid check: skipped (%s); other OS users on this host are not refused.%s "
            "Set %s=on to enforce.",
            reason,
            note,
            ENV_VAR,
        )
        return PeerGate(GateStatus("skipped", reason=reason))

    if raw == "auto":
        reason = detect_skip(env)
        if reason is not None:
            return _skip(reason)
    try:
        lookup = lookup_factory()
    except LookupError as exc:
        return _skip(str(exc))
    failure = probe(lookup)
    if failure is not None:
        return _skip(failure)
    logger.info(
        "peer-uid check: enforcing (%s); loopback connections from other OS users are refused%s",
        lookup.mechanism,
        note,
    )
    return PeerGate(GateStatus("enforcing", mechanism=lookup.mechanism), lookup)


# The process-wide resolution, started once (``ensure_resolving``) and read by
# every connection. A Future rather than a value so connections that arrive
# while the self-probe runs wait for it instead of racing it.
_resolution: concurrent.futures.Future[PeerGate] | None = None
_resolution_lock = threading.Lock()


def ensure_resolving() -> concurrent.futures.Future[PeerGate]:
    """Start resolving the policy in a background thread (idempotent)."""
    global _resolution
    with _resolution_lock:
        if _resolution is None:
            fut: concurrent.futures.Future[PeerGate] = concurrent.futures.Future()

            def _run() -> None:
                from local_operator.server.serve_qos import prioritize_worker_thread

                prioritize_worker_thread()
                try:
                    fut.set_result(resolve_gate())
                except BaseException as exc:  # noqa: BLE001 -- never lock out on a bug here
                    logger.warning("peer-uid check: skipped (resolution failed: %s)", exc)
                    fut.set_result(
                        PeerGate(GateStatus("skipped", reason=f"resolution failed: {exc}"))
                    )

            threading.Thread(target=_run, name="peer-uid-check-resolve", daemon=True).start()
            _resolution = fut
        return _resolution


def current_status() -> dict[str, str] | None:
    """The resolved status for ``/health``, or ``None`` before/without resolution."""
    fut = _resolution
    if fut is None or not fut.done():
        return None
    return fut.result().status.as_dict()


def _is_loopback_sockname(sockname: object) -> bool:
    if not isinstance(sockname, tuple) or len(sockname) < 2:
        return False  # a Unix socket or unknown: not ours to gate
    try:
        return normalize_endpoint(str(sockname[0]), int(sockname[1]))[0].is_loopback
    except ValueError:
        return False


def _peer_gone_probe(transport: Any) -> Callable[[], bool] | None:
    """A cheap "has the client already closed this connection?" probe, or ``None``.

    Peeks the accepted socket without consuming a byte (the connection is paused
    until the verdict, so nothing has been read): an empty read is the client's
    FIN, ``ConnectionResetError`` / ``OSError`` is a reset or closed descriptor,
    and ``BlockingIOError`` is a live, silent peer. Used ONLY to close a
    connection quietly instead of answering it -- a client that has gone cannot
    be served, and its "not found" says nothing about an OS user. It never
    admits: ``None`` here just keeps the pre-existing behaviour.
    """
    if not hasattr(socket, "MSG_PEEK") or not hasattr(socket, "MSG_DONTWAIT"):
        return None
    try:
        sock = transport.get_extra_info("socket")
    except Exception:  # noqa: BLE001 -- no probe is always safe
        return None
    if sock is None:
        return None

    peek_flags = socket.MSG_PEEK | socket.MSG_DONTWAIT
    # Peek directly on the transport's live socket when available (``asyncio``'s
    # ``TransportSocket`` wraps the real socket on ``._sock``). This avoids
    # ``socket.fromfd`` dup+close syscalls on MainThread and preserves the
    # socket's real address family (IPv4 and ``::1`` IPv6 alike).
    raw_sock: Any = sock if callable(getattr(sock, "recv", None)) else getattr(sock, "_sock", None)
    if raw_sock is not None and callable(getattr(raw_sock, "recv", None)):

        def peer_gone_direct() -> bool:
            if transport.is_closing():
                return True  # the connection is already gone on our side too
            try:
                return raw_sock.recv(1, peek_flags) == b""
            except (BlockingIOError, InterruptedError):
                return False  # alive and silent (or transient EINTR)
            except OSError:
                return True  # ECONNRESET / EPIPE / EBADF / ENOTCONN: gone

        return peer_gone_direct

    # Safe fallback for custom/mock transports that expose only ``fileno()``.
    try:
        fd = sock.fileno()
    except Exception:  # noqa: BLE001 -- no probe is always safe
        return None
    if not isinstance(fd, int) or fd < 0 or not hasattr(socket, "fromfd"):
        return None
    family = getattr(sock, "family", None)
    if not isinstance(family, int):
        sockname = transport.get_extra_info("sockname")
        host = str(sockname[0]) if isinstance(sockname, tuple) and sockname else ""
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock_type = getattr(sock, "type", socket.SOCK_STREAM)
    if not isinstance(sock_type, int):
        sock_type = socket.SOCK_STREAM

    def peer_gone_fromfd() -> bool:
        if transport.is_closing():
            return True  # the connection is already gone on our side too
        try:
            probe = socket.fromfd(fd, family, sock_type)
        except OSError:
            return True
        try:
            # MSG_DONTWAIT rather than setblocking(False): a dup shares its file
            # description, so a blocking-flag change would hit the live transport.
            return probe.recv(1, peek_flags) == b""
        except (BlockingIOError, InterruptedError):
            return False  # alive and silent
        except OSError:
            return True
        finally:
            probe.close()

    return peer_gone_fromfd


def _peer_eof_probe(transport: Any) -> Callable[[], bool] | None:
    """Non-blocking kernel EOF probe that detects peer FIN even with buffered data.

    WHY THIS EXISTS ALONGSIDE ``_peer_gone_probe``. When a loopback client writes
    an HTTP request and immediately calls ``close()`` while reading is paused,
    ``recv(1, MSG_PEEK | MSG_DONTWAIT)`` returns the first unread request byte
    (e.g. ``b"G"``) rather than ``b""``, so ``_peer_gone_probe`` reports
    ``False``. On macOS/BSD, ``kqueue`` ``EVFILT_READ`` sets ``KQ_EV_EOF`` even
    while unread bytes sit in ``so_rcv`` (and on Linux/POSIX, ``poll`` with
    ``POLLHUP | POLLERR | POLLNVAL | POLLRDHUP`` surfaces peer hangup/FIN
    without consuming a byte).

    Used STRICTLY AFTER a full-scan lookup miss in :meth:`PeerGate.check` so a
    legitimate client that half-closes via ``shutdown(SHUT_WR)`` still resolves
    to its owning UID and is admitted; never admits on its own.
    """
    kq_ctor: Any = getattr(select, "kqueue", None)
    kevent_ctor: Any = getattr(select, "kevent", None)
    kq_filter_read: int | None = getattr(select, "KQ_FILTER_READ", None)
    kq_ev_add: int | None = getattr(select, "KQ_EV_ADD", None)
    kq_ev_oneshot: int | None = getattr(select, "KQ_EV_ONESHOT", None)
    kq_ev_eof: int | None = getattr(select, "KQ_EV_EOF", None)
    kq_ev_error = int(getattr(select, "KQ_EV_ERROR", 0))
    use_kqueue = (
        callable(kq_ctor)
        and callable(kevent_ctor)
        and isinstance(kq_filter_read, int)
        and isinstance(kq_ev_add, int)
        and isinstance(kq_ev_oneshot, int)
        and isinstance(kq_ev_eof, int)
    )
    poll_ctor: Any = getattr(select, "poll", None)
    poll_mask = (
        int(getattr(select, "POLLHUP", 0))
        | int(getattr(select, "POLLERR", 0))
        | int(getattr(select, "POLLNVAL", 0))
        | int(getattr(select, "POLLRDHUP", 0))
    )
    use_poll = callable(poll_ctor) and poll_mask != 0
    if not use_kqueue and not use_poll:
        return None
    try:
        sock = transport.get_extra_info("socket")
    except Exception:  # noqa: BLE001 -- no probe is always safe
        return None
    if sock is None:
        return None
    raw_sock: Any = (
        sock if callable(getattr(sock, "fileno", None)) else getattr(sock, "_sock", None)
    )
    if raw_sock is None or not callable(getattr(raw_sock, "fileno", None)):
        return None
    try:
        initial_fd = raw_sock.fileno()
    except Exception:  # noqa: BLE001 -- no probe is always safe
        return None
    if isinstance(initial_fd, bool) or not isinstance(initial_fd, int) or initial_fd < 0:
        return None

    kq_flags = (
        (kq_ev_add | kq_ev_oneshot) if (kq_ev_add is not None and kq_ev_oneshot is not None) else 0
    )

    def peer_eof() -> bool:
        if transport.is_closing():
            return True
        try:
            fd = raw_sock.fileno()
        except OSError:
            return True
        except Exception:  # noqa: BLE001 -- fail closed to normal refusal path
            return False
        if isinstance(fd, bool) or not isinstance(fd, int) or fd < 0:
            return True
        if use_kqueue:
            try:
                kq: Any = kq_ctor()
            except OSError:
                return False
            try:
                evs = kq.control([kevent_ctor(fd, filter=kq_filter_read, flags=kq_flags)], 1, 0)
                if not evs:
                    return False
                ev = evs[0]
                # On macOS/BSD, kevent() reports per-event errors (including
                # EBADF on a raced-closed fd) via KQ_EV_ERROR + ev.data rather
                # than raising OSError.
                if kq_ev_error and (ev.flags & kq_ev_error):
                    return ev.data == errno.EBADF
                return bool(ev.flags & kq_ev_eof)
            except OSError as exc:
                return exc.errno == errno.EBADF
            except Exception:  # noqa: BLE001
                return False
            finally:
                kq.close()
        try:
            poller: Any = poll_ctor()
            poller.register(fd, poll_mask)
            evs = poller.poll(0)
            return bool(evs and (evs[0][1] & poll_mask))
        except OSError as exc:
            return exc.errno == errno.EBADF
        except Exception:  # noqa: BLE001
            return False

    return peer_eof


def make_gated_protocol(
    base: type[asyncio.Protocol],
    gate_source: Callable[[], concurrent.futures.Future[PeerGate]] = ensure_resolving,
) -> type[asyncio.Protocol]:
    """Subclass a uvicorn HTTP protocol so each connection is peer-checked first.

    ``connection_made`` is a semi-private uvicorn API; ``tests/unit/server/
    test_peer_uid_check.py`` boots real servers through this class so an
    uvicorn upgrade that changes it fails loudly.
    """

    class PeerCheckedProtocol(base):  # type: ignore[misc,valid-type]
        _peer_check_task: asyncio.Task[None] | None = None

        def connection_made(self, transport: asyncio.BaseTransport) -> None:
            super().connection_made(transport)  # type: ignore[arg-type]
            sockname = transport.get_extra_info("sockname")
            peername = transport.get_extra_info("peername")
            if not _is_loopback_sockname(sockname) or not isinstance(peername, tuple):
                return
            fut = gate_source()
            if fut.done() and not fut.result().enforcing:
                return  # skipped/disabled: zero per-connection cost
            flow = getattr(self, "flow", None)
            # Through uvicorn's FlowControl when present, so its own reading
            # state stays consistent with the transport's.
            (flow or transport).pause_reading()  # type: ignore[union-attr]
            self._peer_check_task = asyncio.get_running_loop().create_task(
                self._peer_verify(transport, fut, peername, sockname)
            )

        def connection_lost(self, exc: Exception | None) -> None:
            # Cancel any in-flight verification immediately so a closed socket
            # never lingers in ``_scan_queue`` or holds a ``MAX_PENDING_LOOKUPS``
            # slot after its transport is gone.
            task = self._peer_check_task
            self._peer_check_task = None
            if task is not None and not task.done():
                try:
                    current = asyncio.current_task()
                except RuntimeError:
                    current = None
                if task is not current:
                    task.cancel()
            super().connection_lost(exc)

        async def _peer_verify(
            self,
            transport: Any,
            fut: concurrent.futures.Future[PeerGate],
            peername: tuple[Any, ...],
            sockname: tuple[Any, ...],
        ) -> None:
            peer_gone = _peer_gone_probe(transport)
            peer_eof = _peer_eof_probe(transport)
            try:
                if transport.is_closing() or (peer_gone is not None and peer_gone()):
                    if not transport.is_closing():
                        transport.close()
                    return
                gate = await asyncio.wrap_future(fut)
                if transport.is_closing() or (peer_gone is not None and peer_gone()):
                    if not transport.is_closing():
                        transport.close()
                    return
                client = normalize_endpoint(str(peername[0]), int(peername[1]))
                server = normalize_endpoint(str(sockname[0]), int(sockname[1]))
                decision = await gate.check(client, server, peer_gone=peer_gone, peer_eof=peer_eof)
            except asyncio.CancelledError:
                if not transport.is_closing():
                    transport.close()
                raise
            except Exception as exc:  # noqa: BLE001 -- fail closed on a bug after enforcing
                logger.warning("peer-uid check: refused a connection on an internal error: %s", exc)
                decision = Decision(False, _RESPONSE_503)
            finally:
                try:
                    current = asyncio.current_task()
                except RuntimeError:
                    current = None
                if self._peer_check_task is current:
                    self._peer_check_task = None
            if transport.is_closing():
                return
            if peer_gone is not None and peer_gone():
                transport.close()
                return
            if decision.admit:
                flow = getattr(self, "flow", None)
                (flow or transport).resume_reading()
                return
            if decision.response:  # empty: the client had already gone (quiet close)
                transport.write(decision.response)
            transport.close()

    PeerCheckedProtocol.__name__ = f"PeerChecked{base.__name__}"
    PeerCheckedProtocol.__qualname__ = PeerCheckedProtocol.__name__
    return PeerCheckedProtocol


_DEFAULT_CLASS: type[asyncio.Protocol] | None = None


def gated_protocol_class() -> type[asyncio.Protocol]:
    """uvicorn's ``auto`` HTTP protocol (httptools if installed, else h11), gated."""
    global _DEFAULT_CLASS
    if _DEFAULT_CLASS is None:
        from uvicorn.protocols.http.auto import AutoHTTPProtocol

        _DEFAULT_CLASS = make_gated_protocol(AutoHTTPProtocol)
    return _DEFAULT_CLASS


#: Import string for ``uvicorn.run(http=...)`` (the ``--reload`` path, where the
#: app and protocol are re-imported in a child process).
PROTOCOL_IMPORT_STRING = "local_operator.server.peer_check:PeerCheckedHTTPProtocol"


def __getattr__(name: str) -> Any:
    # Lazy so importing this module (``/health``) never imports uvicorn's
    # protocol stack; uvicorn's ``import_from_string`` resolves it on demand.
    if name == "PeerCheckedHTTPProtocol":
        return gated_protocol_class()
    raise AttributeError(name)
