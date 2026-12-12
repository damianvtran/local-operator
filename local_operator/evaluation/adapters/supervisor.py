"""POSIX adapter-tree supervision, host verification, and durable rescue."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeGuard

from pydantic import field_validator, model_validator

from local_operator.evaluation.action_surface import LEGACY_ACTION_SURFACE
from local_operator.evaluation.adapters.api import (
    AckResult,
    AdapterResult,
    AdapterSelector,
    AskUserExchangeParams,
    AskUserExchangeResult,
    BeginRescueParams,
    CleanupParams,
    CleanupResult,
    CloseParams,
    ExecuteParams,
    ExecuteResult,
    Handshake,
    HelloParams,
    InspectRequirementsParams,
    ObservationResult,
    ObserveParams,
    PrepareParams,
    PrepareResult,
    ProbeParams,
    ProbeResult,
    RequirementsResult,
    RescueDescriptor,
    ResetStartParams,
    ResolvedSecret,
    RunCommandParams,
    RunCommandResult,
    ScoreParams,
    ScoreResult,
    validate_execution,
    validate_observation,
)
from local_operator.evaluation.adapters.discovery import (
    ResolvedLaunch,
    resolve_launch,
    validate_resolved_launch,
    worker_argv,
)
from local_operator.evaluation.adapters.rpc import RpcClient, RpcRemoteError
from local_operator.evaluation.evidence.media import (
    MediaValidationError,
    validate_media,
)
from local_operator.evaluation.evidence.models import canonical_digest
from local_operator.evaluation.lifecycle import (
    CleanupPlan,
    CleanupReceipt,
    aggregate_cleanup,
    record_cleanup,
)
from local_operator.evaluation.protocol import ArtifactRef, ProtocolModel
from local_operator.evaluation.receipts import ZERO_DIGEST, Digest

if os.name != "posix":  # pragma: no cover - import itself is the explicit diagnostic
    raise RuntimeError("evaluation adapter supervision requires POSIX process groups")

MAX_DIAGNOSTIC_TAIL = 64 * 1024
# Backstops for reading that tail on a FAILURE path. ``QUIET`` is the idle
# window that ends the wait; ``TIMEOUT`` bounds the cost when a worker is
# logging continuously. Both are deliberately short: this runs while sealing a
# failed episode, which must still terminate promptly.
STDERR_SETTLE_QUIET_S = 0.25
STDERR_SETTLE_TIMEOUT_S = 2.0
TERM_GRACE_SECONDS = 5.0
#: The deadline the ambiguous-delivery probe carries, in seconds. Deliberately
#: short and fixed: the observed live guest answered its control server in
#: ~0.2 s, and the probe runs only on an episode that, before it existed, DIED
#: at this failure -- so a genuinely dead guest pays this deadline plus the RPC
#: layer's 1 s cancel grace and then ends exactly as it did before. Not a
#: config knob for the same reason the re-bind itself is not one: the
#: conservatism lives in the probe's fail-closed answer, and a gate would only
#: add a way for the feature to be silently off during the paid run it exists
#: to save.
AMBIGUOUS_PROBE_TIMEOUT_S = 10.0
OWNER_FD_ENV = "LO_ADAPTER_OWNER_FD"
LAUNCH_IDENTITY_ENV = "LO_ADAPTER_LAUNCH_IDENTITY"
REQUEST_FD_ENV = "LO_ADAPTER_REQUEST_FD"
RESPONSE_FD_ENV = "LO_ADAPTER_RESPONSE_FD"
_RESCUE_FILE = "rescue.json"

# Locale and temporary-directory settings are behavior inputs, not credentials.
# Everything else is omitted instead of copying an ambient environment that may
# contain paid-provider, model-route, or benchmark secrets.
_ENV_ALLOW = frozenset({"LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TEMP", "TMP"})
_DENIED_MARKERS = ("OPENAI", "OPENROUTER", "ANTHROPIC", "MODEL", "PROVIDER")


class SupervisionError(RuntimeError):
    pass


class AmbiguousRebindCleared(Exception):
    """A probed ``delivery=ambiguous`` execute failure, cleared for ONE re-bind.

    Raised by ``VerifiedAdapterSession._mutating_call`` INSTEAD of the original
    wire error when, and only when, the failure carries the adapter's declared
    ambiguous-delivery shape (``_ambiguous_delivery_failure``), the session
    still has re-bind budget, and a bounded probe of the environment's control
    server ANSWERED. The original ``RpcRemoteError`` rides along as
    :attr:`original` so every downstream reader -- the bridge's wedge sentence,
    the record, a test -- still sees the real cause, and it is what makes the
    action bridge's re-bind gate depend on the SESSION's verdict rather than on
    the error class alone: an ambiguous delivery the probe could not clear
    arrives as the untouched original and ends the episode exactly as it did
    before the probe existed.

    Deliberately NOT a ``SupervisionError``: this is not a fault of the
    supervision layer, and the poisoned-session gate raises ``SupervisionError``
    for the OPPOSITE ending -- conflating the two would let one be read as the
    other.
    """

    def __init__(self, original: Exception, *, attempt: int, attempts: int) -> None:
        super().__init__(
            f"ambiguous delivery cleared for a bounded re-bind "
            f"(attempt {attempt} of {attempts})"
        )
        #: The original wire error (an answered ``adapter_error``), so every
        #: downstream reader still sees the real cause.
        self.original = original
        #: 1-based count of this episode's re-binds and its bound -- the same
        #: shape ``observation_retry`` records, so the event trail spells both
        #: bounded recoveries the same way (``session_arm`` renders them).
        self.attempt = attempt
        self.attempts = attempts


def _mutation_committed(error: BaseException) -> bool:
    """Did the ADAPTER declare that its mutation applied and only the read failed?

    This is the single predicate that decides whether a failed mutating call
    keeps its session alive, so it is deliberately narrow. It is true only for
    an answered ``adapter_error`` whose worker-built detail carries
    ``phase == "observation"`` -- meaning the adapter raised
    ``ObservationPhaseError`` from ``execute`` after the guest actions
    committed.

    Everything else stays ambiguous and keeps poisoning, and the exclusions
    matter more than the inclusion:

    * A TIMEOUT or a CANCELLED call answers nothing. The worker may still be
      mid-mutation, and ``RpcClient`` has already poisoned the channel.
    * A PROCESS DEATH, a protocol error, or any ``SupervisionError`` raised by
      the parent's own verification arrives as a different exception type and
      never reaches this branch.
    * A ``phase`` of ``"unknown"`` -- the default, and what every adapter that
      has not adopted the contract emits -- is ambiguous by definition, with
      ONE post-hoc exception: a session wired with a re-bind budget may, on
      the declared ambiguous-delivery shape ONLY, run a bounded probe of the
      environment's control server BEFORE the poison decision
      (``_ambiguous_delivery_failure``). A probe that answers clears that one
      failure for the bridge's read-only re-bind; a probe that cannot answer,
      or any other unknown-phase failure, poisons exactly as below.

    A session kept alive here is NOT trusted further than before: the resume
    call re-enters ``_mutating_call``, so a second failure poisons normally.
    """

    return (
        isinstance(error, RpcRemoteError)
        and error.code == "adapter_error"
        and error.detail is not None
        and error.detail.phase == "observation"
    )


def _refused_before_dispatch(error: BaseException) -> bool:
    """Did the WORKER refuse the call before any adapter code ran?

    Kept as its own predicate (rather than imported from ``episode``) so this
    module keeps stating the condition it depends on, exactly as
    ``_mutation_committed`` mirrors ``episode._observation_phase_failure``. The
    two must stay in lockstep with ``episode._refused_before_dispatch``.

    IMPORTANT -- WHERE THIS MAY BE USED. A refusal is NOT a committed mutation:
    the only recovery that fits it is the bridge's read-only ``observe`` re-bind
    (``session_arm._after_failed_execute``). It must NOT license
    ``resume_observation``, whose contract is "the batch committed, skip the
    re-apply". So this is consulted ONLY to keep the session usable after a
    refused ``execute`` (see ``_mutating_call``) -- never to retry or resume.
    """

    return isinstance(error, RpcRemoteError) and error.code == "invalid_state"


def _declared_not_applied(error: BaseException) -> bool:
    """Did the ADAPTER declare that no part of its batch reached the environment?

    True only for an answered ``adapter_error`` whose worker-built detail
    carries ``phase == "not_applied"`` -- the worker writes that value only for
    an ``ActionNotAppliedError`` raised from ``execute`` (``worker._error_phase``).
    Mirrors ``episode._not_applied_failure`` and must stay in lockstep with it,
    for the reason ``_mutation_committed`` states: if the bridge re-bound a case
    this module poisoned, the re-bind's ``observe`` would hit the poison gate.

    SAME RESTRICTION AS ``_refused_before_dispatch``: a not-applied batch did
    not commit, so this keeps the session usable for the bridge's read-only
    ``observe`` re-bind and licenses NOTHING else -- never
    ``resume_observation``, whose contract ("the batch committed, skip the
    re-apply") would bind a never-applied batch to an observation. It is
    consulted only in ``_mutating_call``, scoped to ``execute``.
    """

    return (
        isinstance(error, RpcRemoteError)
        and error.code == "adapter_error"
        and error.detail is not None
        and error.detail.phase == "not_applied"
    )


#: The token an adapter embeds in the execute failure's message when the
#: DELIVERY of the batch is ambiguous -- "the request may have been written,
#: and the guest may have acted on it" (the OSWorld adapter's ``guest_loss``).
#: The adapter side documents both the channel and the spelling: the
#: ``delivery=`` token "is machine-greppable and sits in the HEAD of the line"
#: because "across the worker boundary only the message text travels (the
#: ``delivery=`` token in it), because the RPC error envelope has no adapter
#: field for it".
#:
#: WHY READING A MESSAGE IS DEFENSIBLE HERE when ``_mutation_committed``
#: deliberately keys on a declared closed enum. The two drive opposite
#: decisions. ``phase`` licenses an AUTOMATIC resend (``resume_observation``)
#: -- a wrong read would re-apply a mutation, so only an adapter-declared type
#: may say it. This token licenses nothing on its own: a match is followed by
#: a bounded probe of the guest's control server, and the only thing a false
#: match can buy is that probe plus an UNKNOWN-outcome warning to the model
#: (never a replay, never a "committed" claim). Its failure mode is a probe
#: that fails closed, and producer and consumer ship in the same repository.
#: ANCHORED ON BOTH SIDES to the token's own clause: the declared shape
#: puts it after '; ', so a longer value cannot match by prefix, and
#: neither can prose that merely mentions the words (known negatives in
#: the predicate tests). Agent review round 1: the right-only anchor
#: admitted both.
_AMBIGUOUS_DELIVERY_RE = re.compile(r"(?:^|;\s)delivery=ambiguous(?:[;\s]|$)")


def _ambiguous_delivery_failure(error: BaseException) -> TypeGuard[RpcRemoteError]:
    """Is this the adapter's declared AMBIGUOUS-DELIVERY execute failure?

    True only for an answered ``adapter_error`` whose worker-built detail is an
    ``execute`` call with the default (``unknown``) phase and the adapter's own
    ``delivery=ambiguous`` token in its bounded message. Everything else stays
    on the pre-existing poison path, and the exclusions matter most:

    * The ``not_sent`` verdict is provably un-delivered, and the adapter ships
      it deliberately WITHOUT a retry (the preserved loss refused every
      request for the rest of its episode, so a retry could only lengthen the
      dead time); it is not admitted here either.
    * A ``phase == "observation"`` failure is the declared-committed class
      with its own, stricter route (``_mutation_committed``). The structured
      phase outranks the message prose.
    * A message is never trusted for the METHOD or the phase, only for the
      delivery verdict its producer marks machine-greppable.

    The readers: :meth:`VerifiedAdapterSession._mutating_call` uses this to
    decide whether a probe may run before the poison decision -- and the
    :class:`TypeGuard` return is load-bearing there: the cleared branch hands
    the original error to ``AmbiguousRebindCleared``, whose contract is an
    ``Exception``, and the narrowing is what lets the supervisor do so without
    a cast. The action bridge does NOT read this predicate -- it trusts the
    session's ``AmbiguousRebindCleared`` verdict instead, so a failed probe and
    an exhausted budget reach ``_end_wedged`` unchanged.
    """

    return (
        isinstance(error, RpcRemoteError)
        and error.code == "adapter_error"
        and error.detail is not None
        and error.detail.method == "execute"
        and error.detail.phase == "unknown"
        and _AMBIGUOUS_DELIVERY_RE.search(error.detail.message) is not None
    )


class _Tail:
    """A bounded tail of one drained stream, with an idle signal.

    ``bytes()`` is a snapshot taken from the CALLER's thread while the drainer
    that fills this buffer runs in another one. On a failure path reached
    milliseconds after the process wrote -- and a scripted episode is over in
    milliseconds -- that snapshot can miss the very lines that explain the
    failure. ``settled()`` waits on the drainer's own APPEND NOTIFICATION
    instead of on a clock: every append restarts the idle window, so the wait
    ends only after a genuinely quiet interval, and it ends on the first quiet
    interval rather than after a fixed budget.
    """

    def __init__(self, limit: int = MAX_DIAGNOSTIC_TAIL) -> None:
        self._limit = limit
        self._chunks: deque[bytes] = deque()
        self._size = 0
        self._lock = threading.Lock()
        self._appended = threading.Condition(self._lock)

    def append(self, chunk: bytes) -> None:
        with self._appended:
            self._chunks.append(chunk)
            self._size += len(chunk)
            while self._size > self._limit and self._chunks:
                excess = self._size - self._limit
                first = self._chunks[0]
                if len(first) <= excess:
                    self._chunks.popleft()
                    self._size -= len(first)
                else:
                    self._chunks[0] = first[excess:]
                    self._size -= excess
            self._appended.notify_all()

    def bytes(self) -> bytes:
        with self._lock:
            return b"".join(self._chunks)

    def settled(
        self,
        *,
        quiet: float = STDERR_SETTLE_QUIET_S,
        timeout: float = STDERR_SETTLE_TIMEOUT_S,
    ) -> bytes:
        """The tail, once no append has arrived for ``quiet`` seconds.

        ``timeout`` is the backstop for a worker that logs continuously: the
        window is reset by every append, so without it a busy stream would hold
        the caller indefinitely. It is a backstop, not the assertion -- an
        idle-by-default tail returns as soon as the quiet window passes.
        """

        deadline = time.monotonic() + timeout
        with self._appended:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if not self._appended.wait(min(quiet, remaining)):
                    # No append within a full idle window: the producer has
                    # stopped, so what is here is what there is.
                    break
            return b"".join(self._chunks)


def minimal_environment(
    source: Mapping[str, str],
    *,
    protocol_fds: Mapping[str, int],
) -> dict[str, str]:
    """Construct, never copy, the worker environment from a closed allowlist."""

    environment = {
        name: value
        for name, value in source.items()
        if name in _ENV_ALLOW and not any(marker in name.upper() for marker in _DENIED_MARKERS)
    }
    for name, fd in protocol_fds.items():
        if name not in {OWNER_FD_ENV, REQUEST_FD_ENV, RESPONSE_FD_ENV} or fd < 0:
            raise ValueError("unknown or invalid protocol descriptor")
        environment[name] = str(fd)
    return environment


def _reset_child_signals() -> None:
    """Undo supervisor masks/defaults without mutating host signal state."""

    signal.pthread_sigmask(signal.SIG_SETMASK, [])
    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGPIPE):
        signal.signal(number, signal.SIG_DFL)


def _owned_group(pgid: int) -> bool:
    try:
        return os.getpid() == pgid == os.getpgrp() == os.getpgid(os.getpid())
    except ProcessLookupError:
        return False


def _signal_owned_group(pgid: int, number: int) -> bool:
    """Refuse a stale/recycled PGID immediately before every signal."""

    if not _owned_group(pgid):
        return False
    try:
        os.killpg(pgid, number)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _owner_watch(owner_fd: int, pgid: int) -> None:
    try:
        while os.read(owner_fd, 4096):
            pass
    except OSError:
        pass
    finally:
        try:
            os.close(owner_fd)
        except OSError:
            pass
    if not _signal_owned_group(pgid, signal.SIGTERM):
        return
    time.sleep(TERM_GRACE_SECONDS)
    _signal_owned_group(pgid, signal.SIGKILL)


def supervise_worker(argv: Sequence[str]) -> int:
    """Remain group leader so descendants cannot outlive ownership loss."""

    if not argv:
        raise SupervisionError("supervisor requires a worker command")
    owner_fd = int(os.environ.pop(OWNER_FD_ENV))
    request_fd = int(os.environ[REQUEST_FD_ENV])
    response_fd = int(os.environ[RESPONSE_FD_ENV])
    pgid = os.getpid()
    if not _owned_group(pgid):
        raise SupervisionError("supervisor is not a fresh process-group leader")
    # Core owns group termination.  The leader ignores TERM so its live PID keeps
    # proving that the numeric PGID was not recycled during the grace interval.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    watcher = threading.Thread(target=_owner_watch, args=(owner_fd, pgid), daemon=True)
    watcher.start()
    child_environment = minimal_environment(
        os.environ,
        protocol_fds={REQUEST_FD_ENV: request_fd, RESPONSE_FD_ENV: response_fd},
    )
    identity_payload = os.environ.pop(LAUNCH_IDENTITY_ENV, "")
    try:
        resolved = ResolvedLaunch(**json.loads(identity_payload))
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise SupervisionError("supervisor launch identity is missing or malformed") from error
    validate_resolved_launch(resolved)
    child = subprocess.Popen(
        list(argv),
        stdin=subprocess.DEVNULL,
        stdout=None,
        stderr=None,
        env=child_environment,
        close_fds=True,
        pass_fds=(request_fd, response_fd),
        preexec_fn=_reset_child_signals,
    )
    # The supervisor leader only passes the protocol fds to the worker; it must
    # not hold them open itself, otherwise worker death does not send EOF to the
    # parent and RPC calls hang waiting until the operation timeout expires.
    for fd in (request_fd, response_fd):
        try:
            os.close(fd)
        except OSError:
            pass
    child.wait()
    # Worker EOF must not release descendants.  The leader waits until owner EOF
    # and is then removed with the entire group after the bounded grace period.
    while True:
        signal.pause()


class AdapterSupervisor:
    """Parent-owned handles for one isolated adapter process tree."""

    def __init__(self, selector: AdapterSelector, process: subprocess.Popen[bytes]) -> None:
        self.selector = selector
        self.action_surface = LEGACY_ACTION_SURFACE
        self.process = process
        self.pgid = process.pid
        self.stdout_tail = _Tail()
        self.stderr_tail = _Tail()
        self._owner_fd = -1
        self._request_fd = -1
        self._response_fd = -1
        self.rpc: RpcClient | None = None
        self._drainers: list[threading.Thread] = []
        self._closed = False

    @classmethod
    def launch(
        cls,
        selector: AdapterSelector,
        *,
        environment: Mapping[str, str] | None = None,
    ) -> "AdapterSupervisor":
        resolved = resolve_launch(selector)
        owner_read, owner_write = os.pipe()
        request_read, request_write = os.pipe()
        response_read, response_write = os.pipe()
        protocol_fds = {
            OWNER_FD_ENV: owner_read,
            REQUEST_FD_ENV: request_read,
            RESPONSE_FD_ENV: response_write,
        }
        env = minimal_environment(environment or os.environ, protocol_fds=protocol_fds)
        env[LAUNCH_IDENTITY_ENV] = json.dumps(resolved.__dict__, sort_keys=True)
        # Same flags the worker gets (``discovery.worker_argv``): the leader
        # runs in the workspace too and must leave no bytecode there either.
        argv = (
            selector.python_executable,
            "-I",
            "-s",
            "-E",
            "-B",
            "-m",
            "local_operator.evaluation.adapters.supervisor",
            "--supervise",
            *worker_argv(selector),
        )
        process: subprocess.Popen[bytes] | None = None
        try:
            # The supervisor cannot make subprocess.exec race-free, but comparing
            # captured dev/inode/mode immediately before spawn closes alias and
            # ordinary swap attacks at both parent and leader boundaries.
            validate_resolved_launch(resolved)
            process = subprocess.Popen(
                argv,
                cwd=selector.workspace,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                close_fds=True,
                pass_fds=(owner_read, request_read, response_write),
                start_new_session=True,
            )
            os.close(owner_read)
            os.close(request_read)
            os.close(response_write)
            owner_read = request_read = response_write = -1
            try:
                if process.pid != os.getpgid(process.pid):
                    raise SupervisionError("spawned supervisor is not its process-group leader")
            except ProcessLookupError as error:
                raise SupervisionError("adapter supervisor exited during startup") from error
            instance = cls(selector, process)
            instance._owner_fd = owner_write
            instance._request_fd = request_write
            instance._response_fd = response_read
            instance._start_drainers()
            instance.rpc = RpcClient(
                request_write,
                response_read,
                terminate=instance.terminate,
            )
            return instance
        except Exception:
            for fd in (
                owner_read,
                owner_write,
                request_read,
                request_write,
                response_read,
                response_write,
            ):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            if process is not None:
                _terminate_process_group(process, process.pid)
            raise

    def _start_drainers(self) -> None:
        assert self.process.stdout is not None and self.process.stderr is not None
        for stream, tail in (
            (self.process.stdout, self.stdout_tail),
            (self.process.stderr, self.stderr_tail),
        ):
            thread = threading.Thread(target=_drain, args=(stream, tail), daemon=True)
            thread.start()
            self._drainers.append(thread)

    async def _call_raw(
        self,
        method: Any,
        params: ProtocolModel,
        result_type: type[AdapterResult],
        *,
        timeout: float,
        execution_overhead_seconds_per_action: float = 0.0,
        timeout_context: str | None = None,
    ) -> AdapterResult:
        if self.rpc is None:
            raise SupervisionError("adapter RPC is unavailable")
        # Absent values are DROPPED rather than sent as zero/None: the overhead
        # rate's zero default has to leave an ordinary call byte-identical, and
        # a caller that has no context for the timeout sentence should not put
        # a keyword on the wire for it either.
        extras: dict[str, Any] = {}
        if execution_overhead_seconds_per_action:
            extras["execution_overhead_seconds_per_action"] = execution_overhead_seconds_per_action
        if timeout_context is not None:
            extras["timeout_context"] = timeout_context
        payload = await self.rpc.call(method, params, timeout=timeout, **extras)
        return result_type.model_validate(payload, strict=True)

    async def handshake(self, *, timeout: float = 10.0) -> Handshake:
        result = await self._call_raw(
            "hello", HelloParams(selector=self.selector), Handshake, timeout=timeout
        )
        assert isinstance(result, Handshake)
        # Constructing Handshake already enforces every repeated exact pin; this
        # equality additionally prevents a caller from accepting another selector.
        if result.selector != self.selector:
            await self.terminate()
            raise SupervisionError("adapter handshake selector differs")
        self.action_surface = result.metadata.capabilities.action_surface()
        return result

    async def terminate(self) -> None:
        if self._closed:
            return
        self._closed = True
        _terminate_process_group(self.process, self.pgid)
        self._close_fds()
        await asyncio.to_thread(self.process.wait)
        for thread in self._drainers:
            thread.join(timeout=1)

    async def close(self) -> None:
        if self._closed:
            return
        # Owner EOF is the normal teardown path and exercises the same rescue
        # invariant used when the parent dies unexpectedly.
        if self._owner_fd >= 0:
            os.close(self._owner_fd)
            self._owner_fd = -1
        await asyncio.to_thread(self.process.wait)
        self._closed = True
        self._close_fds()
        for thread in self._drainers:
            thread.join(timeout=1)

    def _close_fds(self) -> None:
        for name in ("_owner_fd", "_request_fd", "_response_fd"):
            fd = getattr(self, name)
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, name, -1)


def _drain(stream: Any, tail: _Tail) -> None:
    """Feed one drained stream into a tail, INCREMENTALLY.

    ``read1`` rather than ``read``: a buffered reader over a pipe treats a
    positive size as a FILL request and blocks until that many bytes arrive or
    the stream ends, so ``stream.read(65536)`` on a live worker publishes
    nothing at all until 64 KiB of chatter accumulates or the process dies.
    That is the opposite of what this tail is for -- the failure path reads it
    WHILE the worker is still running (an exhausted-retries artifact is written
    between two of the worker's own RPC answers) and needs the bytes that are
    there now. ``read1`` returns as soon as one raw read yields anything, so the
    tail is bounded-but-live rather than complete-only-at-EOF.

    Measured, not assumed: with a writer that wrote 6 bytes and stayed alive, a
    reader thread blocked in ``read(65536)`` was still blocked after a second,
    while ``read1(65536)`` returned the same bytes in ~30 ms.
    """

    try:
        while chunk := stream.read1(65536):
            tail.append(chunk)
    except OSError:
        pass
    finally:
        stream.close()


def _terminate_process_group(process: subprocess.Popen[bytes], pgid: int) -> None:
    if process.poll() is not None:
        return
    try:
        identity_matches = process.pid == pgid == os.getpgid(process.pid)
    except ProcessLookupError:
        return
    if not identity_matches:
        raise SupervisionError("refusing to signal an unverified process group")
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=TERM_GRACE_SECONDS)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if process.pid != pgid or os.getpgid(process.pid) != pgid:
            raise SupervisionError("process-group identity changed before SIGKILL")
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return
    process.wait(timeout=TERM_GRACE_SECONDS)


class HostVerifier:
    """Parent-owned episode truth; adapters never grant lifecycle authority."""

    def __init__(self, task_id: str, episode_id: str, artifact_root: Path) -> None:
        self.task_id = task_id
        self.episode_id = episode_id
        self.artifact_root = artifact_root
        self.current_observation: Any | None = None
        self._sequences: set[int] = set()
        self._outstanding_ask: tuple[AskUserExchangeParams, Digest] | None = None
        self._completed_asks: set[str] = set()
        self._score_ids: set[str] = set()

    def accept_initial(self, observation: Any) -> None:
        if self.current_observation is not None or observation.sequence != 0:
            raise SupervisionError("initial adapter observation must be sequence zero")
        self._validate_observation_content(observation)
        self._sequences.add(observation.sequence)
        self.current_observation = observation

    def accept_output(self, observation: Any) -> None:
        self._validate_output(observation)
        self._sequences.add(observation.sequence)
        self.current_observation = observation

    def verify_current_snapshot(self, observation: Any) -> None:
        current = self.current_observation
        if current is None or observation != current:
            raise SupervisionError("adapter snapshot differs from the current observation")
        self._validate_observation_content(observation)

    def _validate_observation_content(self, observation: Any) -> None:
        if (observation.task_id, observation.episode_id) != (
            self.task_id,
            self.episode_id,
        ):
            raise SupervisionError("adapter observation belongs to another task or episode")
        validate_observation(observation)
        for frame in observation.frames:
            data = verify_artifact(self.artifact_root, frame.artifact)
            _verify_frame_geometry(data, frame)

    def validate_execution_result(self, params: ExecuteParams, result: ExecuteResult) -> None:
        if self.current_observation is None:
            raise SupervisionError("execution has no current observation")
        validate_execution(
            params,
            result,
            self.current_observation,
            seen_sequences=self._sequences,
        )
        self._validate_output(result.observation)

    def accept_execution(self, params: ExecuteParams, result: ExecuteResult) -> None:
        self.validate_execution_result(params, result)
        self._sequences.add(result.observation.sequence)
        self.current_observation = result.observation

    def _validate_output(self, observation: Any) -> None:
        current = self.current_observation
        if current is None or observation.sequence != current.sequence + 1:
            raise SupervisionError("adapter output must be the exact next sequence")
        self._validate_observation_content(observation)

    def begin_ask(self, params: AskUserExchangeParams) -> None:
        if params.episode_id != self.episode_id:
            raise SupervisionError("ask-user exchange belongs to another episode")
        if (
            self._outstanding_ask is not None
            or params.answer is not None
            or params.ask_id in self._completed_asks
        ):
            raise SupervisionError("ask-user exchange must begin once without an answer")
        request_digest = self._ask_request_digest(params)
        self._outstanding_ask = (params, request_digest)

    def validate_ask_completion(
        self,
        params: AskUserExchangeParams,
        result: AskUserExchangeResult | None = None,
        *,
        answer_owner: str = "host",
    ) -> None:
        outstanding = self._outstanding_ask
        request_digest = self._ask_request_digest(params)
        if (
            params.episode_id != self.episode_id
            or outstanding is None
            or outstanding[1] != request_digest
            or outstanding[0].ask_id != params.ask_id
            or (
                result is not None
                and (result.ask_id != params.ask_id or result.request_digest != request_digest)
            )
            or (answer_owner == "host" and params.answer is None)
            or (answer_owner == "adapter" and params.answer is not None)
        ):
            raise SupervisionError("ask-user response is stale, unsolicited, or mismatched")

        if result is not None:
            if answer_owner == "host" and result.answer is not None:
                raise SupervisionError("host-owned ask cannot return an adapter answer")
            if answer_owner == "adapter" and result.accepted and result.answer is None:
                raise SupervisionError("accepted adapter-owned ask requires a public answer")

    def finish_ask(
        self,
        params: AskUserExchangeParams,
        result: AskUserExchangeResult,
        *,
        answer_owner: str = "host",
    ) -> None:
        self.validate_ask_completion(params, result, answer_owner=answer_owner)
        self._completed_asks.add(params.ask_id)
        self._outstanding_ask = None

    @staticmethod
    def _ask_request_digest(params: AskUserExchangeParams) -> Digest:
        # The answer and retry operation key are completion data. Everything
        # model-visible in the initiating request remains immutable.
        return params.request_digest

    def accept_score(self, params: ScoreParams, result: ScoreResult) -> None:
        if params.episode_id != self.episode_id:
            raise SupervisionError("score belongs to another episode")
        if result.score.score_id in self._score_ids:
            raise SupervisionError("score artifact identity is duplicated")
        if result.score.details is not None:
            reference = ArtifactRef.model_validate(
                result.score.details.model_dump(mode="json"), strict=True
            )
            verify_artifact(self.artifact_root, reference)
        # Consume identity only after every referenced byte passed verification,
        # so a missing artifact can be repaired and retried safely.
        self._score_ids.add(result.score.score_id)


class VerifiedAdapterSession:
    """Typed application surface that cannot bypass parent-owned verification."""

    def __init__(
        self,
        supervisor: AdapterSupervisor,
        verifier: HostVerifier,
        *,
        rescue_required: Callable[[], None] | None = None,
        answer_owner: str = "host",
        execution_overhead_seconds_per_action: float = 0.0,
        ambiguous_rebind_budget: int = 0,
    ) -> None:
        if answer_owner not in ("host", "adapter"):
            raise SupervisionError("invalid ask-user answer ownership")
        # A bool or a negative here would silently mean something else: the
        # budget is compared with ``<`` against a count of re-binds, so ``True``
        # would read as a budget of 1 and a negative value as a gate that is
        # off for a reason nobody can see in the constructor call. Same trap,
        # same treatment as the episode config's counters.
        if (
            isinstance(ambiguous_rebind_budget, bool)
            or not isinstance(ambiguous_rebind_budget, int)
            or ambiguous_rebind_budget < 0
        ):
            raise SupervisionError("ambiguous_rebind_budget must be a non-negative integer")
        self._answer_owner = answer_owner
        self._supervisor = supervisor
        self._execution_overhead_seconds_per_action = execution_overhead_seconds_per_action
        self.verifier = verifier
        self._rescue_required = rescue_required or (lambda: None)
        self._rescue_descriptor_id: Digest | None = None
        self._cleanup_plan: CleanupPlan | None = None
        self._poisoned = False
        #: The episode's ambiguous-delivery re-bind budget and its count. The
        #: budget is supplied by the ARM that wires the consumer (the session
        #: arm's bridge); the default 0 means an ambiguous delivery poisons
        #: exactly as it did before the probe existed, which is what every
        #: other caller -- the runner's reply-channel arm today -- keeps.
        self._ambiguous_rebind_budget = ambiguous_rebind_budget
        self._ambiguous_rebinds = 0

    def mark_rescue_persisted(self, descriptor_id: Digest) -> None:
        self._rescue_descriptor_id = descriptor_id

    def _ensure_usable(self) -> None:
        if self._poisoned:
            raise SupervisionError("adapter session is poisoned; rescue is required")

    async def _poison_after_ambiguous_mutation(self) -> None:
        if self._poisoned:
            return
        self._poisoned = True
        self._rescue_required()
        await asyncio.shield(self._supervisor.terminate())

    async def _probe_control_server(self) -> bool:
        """ONE bounded liveness question to the environment's control server.

        Sent only on the ambiguous-delivery path (see
        ``_ambiguous_delivery_failure``) and only while the episode's re-bind
        budget stands. The deadline is ``AMBIGUOUS_PROBE_TIMEOUT_S`` -- a
        short, fixed bound, not a step timeout -- so a genuinely dead guest
        still fails fast: the caller then poisons and re-raises the original
        error exactly as it did before this method existed. Every way the
        probe can fail (the RPC refused, the worker gone, the guest not
        answering, an adapter predating the method) returns False, and False
        never clears a re-bind.

        WHY NOT ``observe``. ``observe`` deliberately answers the LAST
        ACCEPTED observation from the worker's own memory and never touches
        the guest -- the read-back recovery depends on that (an observe that
        live-read would turn every read-back recovery into a wedge; pinned in
        ``test_fake_end_to_end``). It therefore cannot say whether the control
        server that dropped the in-flight execute is serving again, which is
        the one fact this gate turns on.
        """

        try:
            result = await self._supervisor._call_raw(
                "probe",
                ProbeParams(episode_id=self.verifier.episode_id),
                ProbeResult,
                timeout=AMBIGUOUS_PROBE_TIMEOUT_S,
            )
        except Exception:
            # Fail closed, and do not let the probe's OWN failure become a
            # second diagnostic: the caller re-raises the original error, so
            # the ending stays the one the episode actually died from.
            return False
        return isinstance(result, ProbeResult) and result.reachable is True

    async def _mutating_call(
        self,
        method: Any,
        params: ProtocolModel,
        result_type: type[AdapterResult],
        *,
        timeout: float,
        validate: Callable[[AdapterResult], None],
        execution_overhead_seconds_per_action: float = 0.0,
        timeout_context: str | None = None,
    ) -> AdapterResult:
        self._ensure_usable()
        # Built exactly as ``AdapterSupervisor._call_raw`` builds its own kwargs:
        # a None context is DROPPED, not sent. The in-process doubles that
        # replace the supervisor mirror that method's signature, and an
        # unconditional keyword turned every ``execute``/``observe`` into a
        # TypeError in them (the whole adapters/osworld suite went red when
        # the score context was introduced).
        extras: dict[str, Any] = {}
        if execution_overhead_seconds_per_action:
            extras["execution_overhead_seconds_per_action"] = execution_overhead_seconds_per_action
        if timeout_context is not None:
            extras["timeout_context"] = timeout_context
        try:
            result = await self._supervisor._call_raw(
                method, params, result_type, timeout=timeout, **extras
            )
            validate(result)
            return result
        except BaseException as error:
            # A refused ``execute`` (``invalid_state``, emitted before
            # ``_dispatch``) applied NOTHING, but the bridge still needs the
            # session usable to run its read-only ``observe`` re-bind -- so the
            # refusal does not poison. Scoped to ``execute`` on purpose: the
            # bridge's re-bind is the only consumer, and widening every mutating
            # method would be scope drift (``_mutation_committed`` stays the
            # committed-class predicate). The refusal never licenses a resume.
            # A DECLARED not-applied ``execute`` (``ActionNotAppliedError``)
            # joins the refusal for the same reason: nothing reached the
            # environment, so the bridge's read-only re-bind is safe. It is a
            # structured phase, not a message match, so it needs no probe.
            stays_usable = _mutation_committed(error) or (
                method == "execute"
                and (_refused_before_dispatch(error) or _declared_not_applied(error))
            )
            if stays_usable:
                raise
            # The ambiguous-delivery gate (``_ambiguous_delivery_failure``):
            # the one failure that may still be CLARIFIED after the fact. A
            # bounded probe of the environment's control server decides
            # whether the session stays usable for the bridge's read-only
            # re-bind, and the original error rides the clearance so no reader
            # loses the cause. Everything the probe cannot answer -- including
            # an exhausted budget -- keeps today's poison-and-end path
            # untouched, byte for byte.
            if (
                method == "execute"
                and _ambiguous_delivery_failure(error)
                and self._ambiguous_rebinds < self._ambiguous_rebind_budget
            ):
                # A cancellation (or anything else the probe raises --
                # ``_probe_control_server`` already collapses ordinary
                # failures to False) must not skip the poison every other
                # non-cleared ending performs: today's code poisons on the
                # way out of a cancelled call, and the probe is inside the
                # same call. Then the exception propagates exactly as it
                # would have without the probe. (agent review round 1.)
                try:
                    answered = await self._probe_control_server()
                except BaseException:
                    await self._poison_after_ambiguous_mutation()
                    raise
                if answered:
                    self._ambiguous_rebinds += 1
                    raise AmbiguousRebindCleared(
                        error,
                        attempt=self._ambiguous_rebinds,
                        attempts=self._ambiguous_rebind_budget,
                    ) from error
            await self._poison_after_ambiguous_mutation()
            raise

    async def inspect_requirements(
        self, params: InspectRequirementsParams, *, timeout: float
    ) -> RequirementsResult:
        result = await self._supervisor._call_raw(
            "inspect_requirements", params, RequirementsResult, timeout=timeout
        )
        assert isinstance(result, RequirementsResult)
        return result

    async def prepare(self, params: PrepareParams, *, timeout: float) -> PrepareResult:
        if params.episode_id != self.verifier.episode_id:
            raise SupervisionError("prepare belongs to another episode")
        self._ensure_usable()
        if self._rescue_descriptor_id is None:
            raise SupervisionError("prepare requires a persisted rescue descriptor")

        def validate(result: AdapterResult) -> None:
            if not isinstance(result, PrepareResult):
                raise SupervisionError("prepare returned the wrong result")
            if result.cleanup_plan.episode_id != self.verifier.episode_id:
                raise SupervisionError("cleanup plan belongs to another episode")

        result = await self._mutating_call(
            "prepare", params, PrepareResult, timeout=timeout, validate=validate
        )
        assert isinstance(result, PrepareResult)
        self._cleanup_plan = result.cleanup_plan
        return result

    async def reset_start(self, params: ResetStartParams, *, timeout: float) -> ObservationResult:
        if (params.task_id, params.episode_id) != (
            self.verifier.task_id,
            self.verifier.episode_id,
        ):
            raise SupervisionError("reset belongs to another task or episode")
        # The root announced to the worker and the root the verifier reads from
        # are the same authorization, so they are checked against each other
        # rather than trusted to have been populated consistently. A caller that
        # points the adapter at one directory while verifying another would get
        # silent "artifact path is unsafe" failures at the first frame; worse, a
        # root that merely resolves to the verifier's would make the mismatch
        # depend on symlink state at call time.
        if params.artifact_root != str(self.verifier.artifact_root):
            raise SupervisionError("reset artifact root differs from the verified root")
        self._ensure_usable()
        ack = await self._mutating_call(
            "reset_start",
            params,
            AckResult,
            timeout=timeout,
            validate=lambda result: (
                None
                if isinstance(result, AckResult)
                else (_ for _ in ()).throw(SupervisionError("reset returned the wrong result"))
            ),
        )
        assert isinstance(ack, AckResult)
        initial = await self._supervisor._call_raw(
            "observe",
            ObserveParams(episode_id=params.episode_id),
            ObservationResult,
            timeout=timeout,
        )
        assert isinstance(initial, ObservationResult)
        self.verifier.accept_initial(initial.observation)
        return initial

    async def observe(self, params: ObserveParams, *, timeout: float) -> ObservationResult:
        """Read the accepted snapshot, or adopt an explicit live capture.

        Default requests must equal the accepted snapshot. ``fresh=True`` is
        the declared not-applied recovery's opt-in: it captures actual state
        and must pass exact-next-sequence/content/artifact validation before
        the verifier adopts the binding. Neither mode applies input or creates
        an execution receipt, and failures in EITHER mode poison deliberately.

        ``observe`` is READ-ONLY, so a failure here is not an ambiguous
        mutation and the poison below is stricter than the mutating-call rule
        requires. That was examined against two lost paid episodes
        (ep-e46c789ca818, ep-ffda3fc88f81) and left as is, for two reasons that
        should be re-checked rather than re-derived if this path ever changes:

        * Neither episode failed here. Both died in ``execute`` -- their
          journals carry equal action_batch and environment_step counts with
          the error immediately after the decision -- which is mutating, and
          retrying a possibly-applied mutation is unsafe.
        * This method now has one caller on the episode path: the action
          bridge's re-bind seam (``session_arm._make_recover``), which reads
          the environment's current snapshot after an execute failure the
          adapter declared committed. There the poison below is load-bearing
          rather than incidental: a re-read that cannot answer is what marks
          the session rescue-required and takes the run out of scoring, so a
          wedge seals ``failed``/``bridge-wedged`` + ``rescue_required: true``
          instead of an ambiguous outcome. Relaxing it would change that
          ending rather than rescue anything.

        The mutating boundary itself is never negotiable: ``prepare``,
        ``reset_start``, ``execute``, ``ask_user_exchange``, ``score`` and
        ``cleanup`` go through ``_mutating_call`` and must stay non-retryable.
        """

        self._ensure_usable()
        if params.episode_id != self.verifier.episode_id:
            raise SupervisionError("observe belongs to another episode")
        try:
            result = await self._supervisor._call_raw(
                "observe", params, ObservationResult, timeout=timeout
            )
            assert isinstance(result, ObservationResult)
            if params.fresh:
                # A read-only capture advances the OBSERVATION binding, not an
                # applied-action count. Reuse exact-next/content/artifact checks:
                # an unsupported adapter returning cache must fail closed, not
                # silently label old pixels fresh. No execution receipt exists.
                self.verifier.accept_output(result.observation)
            else:
                self.verifier.verify_current_snapshot(result.observation)
        except BaseException:
            await self._poison_after_ambiguous_mutation()
            raise
        return result

    async def run_command(self, params: RunCommandParams, *, timeout: float) -> RunCommandResult:
        """A command may mutate target state; ambiguous failures poison, never retry."""
        if self.verifier.current_observation is None:
            raise SupervisionError("run_command has no current observation")
        if params.episode_id != self.verifier.current_observation.episode_id:
            raise SupervisionError("run_command belongs to another episode")
        result = await self._mutating_call(
            "run_command",
            params,
            RunCommandResult,
            timeout=timeout,
            validate=lambda value: (
                None
                if isinstance(value, RunCommandResult)
                else (_ for _ in ()).throw(
                    SupervisionError("run_command returned the wrong result")
                )
            ),
        )
        assert isinstance(result, RunCommandResult)
        # Capability negotiation trusts the adapter to execute, not to enforce
        # our context budget. Cap each UTF-8 stream again at the host boundary.
        from local_operator.evaluation.adapters.api import cap_command_output

        updates: dict[str, Any] = {}
        for stream in ("stdout", "stderr"):
            text, byte_count, truncated = cap_command_output(
                getattr(result, stream), params.max_output_bytes
            )
            updates[stream] = text
            updates[f"{stream}_bytes"] = max(getattr(result, f"{stream}_bytes"), byte_count)
            updates[f"{stream}_truncated"] = getattr(result, f"{stream}_truncated") or truncated
        return result.model_copy(update=updates)

    async def execute(
        self,
        params: ExecuteParams,
        *,
        timeout: float,
        execution_overhead_seconds_per_action: float | None = None,
    ) -> ExecuteResult:
        current = self.verifier.current_observation
        if current is None:
            raise SupervisionError("execute has no current observation")
        params.action_batch.validate_for(current)
        # Known unsupported input has not touched the worker and must not enter
        # the ambiguous-mutation poison path. Legacy/fake supervisors fail closed
        # for the new action until their handshake explicitly advertises it.
        surface = getattr(self._supervisor, "action_surface", LEGACY_ACTION_SURFACE)
        surface.validate_batch(params.action_batch)
        self._ensure_usable()
        result = await self._mutating_call(
            "execute",
            params,
            ExecuteResult,
            timeout=timeout,
            validate=lambda value: (
                self.verifier.validate_execution_result(params, value)
                if isinstance(value, ExecuteResult)
                else (_ for _ in ()).throw(SupervisionError("execute returned the wrong result"))
            ),
            execution_overhead_seconds_per_action=(
                self._execution_overhead_seconds_per_action
                if execution_overhead_seconds_per_action is None
                else execution_overhead_seconds_per_action
            ),
        )
        assert isinstance(result, ExecuteResult)
        self.verifier.accept_execution(params, result)
        return result

    async def resume_observation(self, params: ExecuteParams, *, timeout: float) -> ExecuteResult:
        """Re-read the state a COMMITTED batch produced. Never re-applies it.

        Callable only after that same batch failed with ``phase ==
        "observation"``, i.e. after the adapter declared the mutation committed
        and only the read-back lost. The caller (``episode._execute_batch``)
        owns that gate; this method owns the verification, which is not
        weakened by one clause:

        * ``resume_observation=True`` is set here rather than accepted from the
          caller, so the obligation "do not apply this batch again" is stated
          by the boundary that guarantees it.
        * A fresh ``operation_id`` per attempt. The original key would replay
          the worker's cached ERROR verbatim -- correct behaviour for the
          operation cache, and exactly wrong for a read whose outcome is not
          yet decided.
        * The result is checked by the ordinary ``validate_execution`` +
          ``_validate_output`` path: exact next sequence, content-derived
          identity, receipt bound to this batch and this input observation, and
          every frame artifact re-opened by digest under the parent's own root
          with ``O_NOFOLLOW``. A resumed observation clears the same bar as a
          normal one.

        Still a ``_mutating_call``: a failure here poisons and requires rescue
        exactly as before. Recovery adds attempts, never a weaker failure mode.
        """

        current = self.verifier.current_observation
        if current is None:
            raise SupervisionError("resume has no current observation")
        # The batch must still bind to the observation the model acted on. A
        # resume that arrived after the verifier moved on would be reading for
        # a step that is already closed.
        params.action_batch.validate_for(current)
        self._ensure_usable()
        resumed = params.model_copy(update={"resume_observation": True})
        result = await self._mutating_call(
            "execute",
            resumed,
            ExecuteResult,
            timeout=timeout,
            validate=lambda value: (
                self.verifier.validate_execution_result(resumed, value)
                if isinstance(value, ExecuteResult)
                else (_ for _ in ()).throw(SupervisionError("execute returned the wrong result"))
            ),
        )
        assert isinstance(result, ExecuteResult)
        self.verifier.accept_execution(resumed, result)
        return result

    def begin_ask(self, params: AskUserExchangeParams) -> None:
        # Every application entry point passes the same poison gate, so a
        # poisoned session cannot accumulate new episode state locally either.
        self._ensure_usable()
        self.verifier.begin_ask(params)

    async def finish_ask(
        self, params: AskUserExchangeParams, *, timeout: float
    ) -> AskUserExchangeResult:
        self._ensure_usable()
        # This prospective check rejects changed prompts before an adapter call.
        self.verifier.validate_ask_completion(params, answer_owner=self._answer_owner)
        # Both owners use one existing exchange RPC. In adapter mode the null
        # answer requests generation; completion is local, never a second call.
        result = await self._mutating_call(
            "ask_user_exchange",
            params,
            AskUserExchangeResult,
            timeout=timeout,
            validate=lambda value: (
                self.verifier.validate_ask_completion(
                    params, value, answer_owner=self._answer_owner
                )
                if isinstance(value, AskUserExchangeResult)
                else (_ for _ in ()).throw(SupervisionError("ask returned the wrong result"))
            ),
        )
        assert isinstance(result, AskUserExchangeResult)
        self.verifier.finish_ask(params, result, answer_owner=self._answer_owner)
        return result

    async def score(
        self, params: ScoreParams, *, timeout: float, timeout_context: str | None = None
    ) -> ScoreResult:
        """Score the state reached, under ``timeout``.

        ``timeout_context`` reaches only the timeout sentence; the runner
        passes the episode's step count so a reader of the fatal can tell a
        long legitimate episode from a wedged scorer without the run root.
        """
        if params.episode_id != self.verifier.episode_id:
            raise SupervisionError("score belongs to another episode")
        self._ensure_usable()
        result = await self._mutating_call(
            "score",
            params,
            ScoreResult,
            timeout=timeout,
            timeout_context=timeout_context,
            validate=lambda value: (
                self.verifier.accept_score(params, value)
                if isinstance(value, ScoreResult)
                else (_ for _ in ()).throw(SupervisionError("score returned the wrong result"))
            ),
        )
        assert isinstance(result, ScoreResult)
        return result

    async def cleanup(self, params: CleanupParams, *, timeout: float) -> tuple[CleanupReceipt, ...]:
        self._ensure_usable()
        plan = self._cleanup_plan
        if (
            plan is None
            or params.cleanup_plan != plan
            or params.cleanup_plan.episode_id != self.verifier.episode_id
        ):
            raise SupervisionError("cleanup differs from the prepared cleanup plan")
        selected = {
            action.action_id: action
            for action in plan.actions
            if action.action_id in params.action_ids
        }
        if set(selected) != set(params.action_ids):
            raise SupervisionError("cleanup selects an action outside the prepared plan")
        receipts: tuple[CleanupReceipt, ...] = ()

        def validate(value: AdapterResult) -> None:
            nonlocal receipts
            if not isinstance(value, CleanupResult):
                raise SupervisionError("cleanup returned the wrong result")
            if len(value.outcomes) != len(selected) or {
                outcome.action_id for outcome in value.outcomes
            } != set(selected):
                raise SupervisionError("cleanup outcomes differ from selected actions")
            receipts = tuple(
                record_cleanup(
                    plan,
                    outcome.action_id,
                    status=outcome.status,
                    evidence_code=outcome.evidence_code,
                    duration_ms=outcome.duration_ms,
                )
                for outcome in value.outcomes
            )

        await self._mutating_call(
            "cleanup", params, CleanupResult, timeout=timeout, validate=validate
        )
        return receipts

    async def close(self, params: CloseParams, *, timeout: float) -> AckResult:
        if params.episode_id not in (None, self.verifier.episode_id):
            raise SupervisionError("close belongs to another episode")
        result = await self._supervisor._call_raw("close", params, AckResult, timeout=timeout)
        assert isinstance(result, AckResult)
        return result


def _errno_detail(error: OSError) -> str:
    """Name an OSError's cause so a bundle reader can act on it.

    BOTH HALVES ARE CARRIED, because they answer different questions: the
    symbol (``ENOENT``/``ELOOP``/``ENOTDIR``) is what an operator greps for
    across episodes and is stable across locales, while ``strerror`` is the
    system's own sentence for a reader who does not have the symbol to hand.
    ``errno`` is stdlib, so the import widens no dependency of this layer.
    """

    if error.errno is None:
        return "no errno"
    symbol = errno.errorcode.get(error.errno, f"errno {error.errno}")
    return f"{symbol}: {error.strerror}" if error.strerror else symbol


def _file_kind(mode: int) -> str:
    """What kind of filesystem object a stat mode describes.

    ``verify_artifact`` refuses everything that is not a regular file, and the
    kind is the half of that fact an operator cannot guess from the digest
    name: a FIFO is a worker attacking the parent's LIVENESS, while a directory
    or a short zero-filled file is usually a publication whose bytes never
    landed.

    THIS IS A PURE MODE MAPPING, so it names every kind it is asked about and
    the names a BUNDLE can actually show are a strict subset of them. Through
    ``verify_artifact`` the kinds that clause can report are a fifo, a character
    or block device, and a directory -- anything the open admits that is not
    regular (a device node is reachable BY THE CLAUSE but not by a stock worker,
    which needs privilege to create one). A symlink and a socket are not: the
    open carries ``O_NOFOLLOW``, so a symlink is refused there with ``ELOOP``,
    and a socket node is refused there too (``EOPNOTSUPP`` on macOS, ``ENXIO``
    on Linux) -- both before any ``fstat``, so both land in the path clause with
    an errno rather than here with a kind. The two therefore stay in the table
    below as defence in depth, for a caller that stats a name it did not open
    itself, and the mapping is deliberately NOT trimmed to the set a bundle can
    show: a socket or symlink mode must not degrade into the raw-mode fallback,
    which is the least legible answer this function can give. Whether a kind can
    reach a bundle is documented on ``verify_artifact``, which is where that
    promise belongs.
    """

    kind = stat.S_IFMT(mode)
    for flag, name in (
        (stat.S_IFIFO, "fifo"),
        (stat.S_IFSOCK, "socket"),
        (stat.S_IFCHR, "character device"),
        (stat.S_IFBLK, "block device"),
        (stat.S_IFDIR, "directory"),
        (stat.S_IFLNK, "symlink"),
    ):
        if kind == flag:
            return name
    return f"filesystem object of mode 0o{kind:o}"


def verify_artifact(root: Path, reference: ArtifactRef) -> bytes:
    """Read one content-addressed artifact without following attacker links.

    EVERY REFUSAL NAMES ITS OWN CAUSE AND THE VALUES THAT DECIDED IT. One
    sentence used to cover both halves of the file check below -- the wrong
    file TYPE and the wrong SIZE -- and that cost a real episode its diagnosis:
    task_012 of the deepseek-flash canary batch died as ``ep-455d62d3cc35``
    after 88 steps of genuine work with only "artifact is not a matching
    regular file" in the bundle, and nothing in the evidence could separate a
    truncated publication from a FIFO a hostile worker had published. A bundle
    reader has no live process to interrogate, no ``ls`` to run, and no second
    attempt, so for a fatal refusal the message IS the diagnosis and each
    branch has to carry it. What each refusal means:

    * ``artifact root is unsafe or unavailable`` -- the parent's own directory,
      not the artifact, could not be opened (a wrong or unmounted root).
    * ``artifact path is unsafe or unavailable`` -- the name could not be
      opened inside that directory: never published (``ENOENT``), a symlink
      refused by ``O_NOFOLLOW`` (``ELOOP``), a socket node (``EOPNOTSUPP`` on
      macOS, ``ENXIO`` on Linux), or not a directory in the path.
    * ``artifact is not a regular file`` -- SOMETHING is there and its kind is
      named. The kinds this can actually print are a fifo, a character or block
      device, and a directory; ``_file_kind`` also names symlinks and sockets,
      but neither reaches this clause because the open above refuses both first
      (see that function on why they are kept anyway).
    * ``artifact byte count differs`` -- a regular file whose size is not the
      declared ``byte_count``. A 0-byte file at a digest name is the signature
      of a publication interrupted after the file was created but before its
      bytes landed, which is exactly what a full disk produces.
    * ``artifact exceeds its declared size`` -- the file grew past the declared
      size while it was being read. Reported as a lower bound, because the read
      stops at one byte past the declaration.
    * ``artifact verification failed on I/O`` -- the name OPENED, and the
      ``fstat``/``read``/``close`` that followed failed. A separate clause from
      the path refusal because a fault on an artifact that opened is not a
      missing or unpublishable name: the two send an operator to different
      places, one to the worker's publication and one to the filesystem.
    * ``artifact digest differs`` / ``artifact media differs`` -- the bytes are
      the declared length but not the declared content.
    """

    name = reference.sha256
    # O_NONBLOCK is a LIVENESS guard, not a performance hint. The S_ISREG check
    # below sits BEHIND this open, so without it a worker that publishes a FIFO
    # under an honest-looking digest name blocks the caller inside the kernel
    # until a writer appears -- which never happens. That wedges the parent
    # permanently: verify_artifact runs synchronously on the event-loop thread
    # (episode._record_observation, HostVerifier._validate_observation_content)
    # and AFTER the mutating call's wait_for has already closed, so no timeout,
    # poison, rescue, or process-group teardown can fire. On a regular file
    # O_NONBLOCK is a POSIX no-op -- same S_ISREG, size, and bytes -- so the
    # FIFO simply returns immediately and falls into the "artifact is not a
    # regular file" refusal below.
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        root_fd = os.open(root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError as error:
        # CONVERTED, and the conversion is deliberate on both counts. Every
        # caller of verify_artifact handles SupervisionError and none of them
        # catches OSError around the call, so a raw FileNotFoundError used to
        # escape the whole supervision layer and reach the bundle with no
        # statement of WHAT failed to open. The second consequence is the
        # bundle's diagnostic_code, which _diagnostic_code derives from the
        # exception's class name: this failure class used to record
        # "filenotfounderror"/"permissionerror"/"notadirectoryerror" and now
        # records "supervisionerror". That rebucketing is INTENDED rather than
        # tolerated -- the root open is the parent's own directory, not a
        # worker-supplied artifact, so it does not belong in the same bucket as
        # an artifact refusal, and the message's own "artifact root is unsafe
        # or unavailable" prefix is what separates the two inside the new
        # bucket. category (adapter), reason (crash) and retryable (False) are
        # unchanged, so no acceptance decision moves with it.
        raise SupervisionError(
            f"artifact root is unsafe or unavailable: {root} ({_errno_detail(error)})"
        ) from error
    try:
        try:
            fd = os.open(name, flags, dir_fd=root_fd)
        except OSError as error:
            raise SupervisionError(
                f"artifact path is unsafe or unavailable: {name} could not be opened in the "
                f"artifact root ({_errno_detail(error)})"
            ) from error
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise SupervisionError(
                    f"artifact is not a regular file: {name} is a "
                    f"{_file_kind(info.st_mode)} (size={info.st_size}, declared "
                    f"{reference.byte_count} bytes of {reference.media_type})"
                )
            if info.st_size != reference.byte_count:
                raise SupervisionError(
                    f"artifact byte count differs: {name} declares "
                    f"{reference.byte_count} bytes of {reference.media_type} but the file "
                    f"holds {info.st_size} bytes"
                )
            data = bytearray()
            while chunk := os.read(fd, min(65536, reference.byte_count + 1 - len(data))):
                data.extend(chunk)
                if len(data) > reference.byte_count:
                    # The count read is carried as a LOWER BOUND, not as a size:
                    # the read above is capped at byte_count + 1 so the loop
                    # stops at the first byte past the declaration, and the file
                    # may be longer still. "Supplied at least" is the most a
                    # single bounded read can honestly say.
                    raise SupervisionError(
                        f"artifact exceeds its declared size: {name} declares "
                        f"{reference.byte_count} bytes but the file supplied at least "
                        f"{len(data)} bytes"
                    )
        finally:
            os.close(fd)
    except OSError as error:
        # Reached by fstat/read/close on an artifact that OPENED successfully,
        # which is a different fault from a name that would not open at all --
        # so it does not borrow either of the two messages above.
        raise SupervisionError(
            f"artifact verification failed on I/O: {name} ({_errno_detail(error)})"
        ) from error
    finally:
        os.close(root_fd)
    raw = bytes(data)
    actual = hashlib.sha256(raw).hexdigest()
    if actual != name:
        raise SupervisionError(
            f"artifact digest differs: {name} declares {reference.byte_count} bytes of "
            f"{reference.media_type} but the bytes hash to {actual}"
        )
    try:
        validate_media(raw, reference.media_type)
    except MediaValidationError as error:
        raise SupervisionError(
            f"artifact media differs: {name} declares {reference.media_type} but the bytes "
            f"are not valid {reference.media_type}: {error}"
        ) from error
    return raw


def _verify_frame_geometry(data: bytes, frame: Any) -> None:
    """Refuse a frame whose pixels disagree with the geometry it publishes.

    The model is TOLD ``model_visible`` (the runner's frames line), validates
    its coordinates against it, and the adapter converts them back through the
    same field. Nothing so far checks that the IMAGE is that size, so an
    adapter that resized without updating its geometry — or a runner-side
    rewrite of frame pixels, which is the drift this makes impossible — would
    silently miscalibrate every click for the rest of the episode.

    Header-only (``sniff_image`` reads dimensions without decoding), so it is
    cheap enough to run on every observation, which is where it has to run:
    the invariant is worth nothing if it is sampled.

    A format whose header does not carry dimensions is accepted rather than
    refused. ``validate_media`` has already agreed the bytes are the declared
    media type; failing here on an unreadable header would refuse honest
    frames to catch nothing, since a dishonest adapter would simply pick such
    a format.
    """

    from local_operator.media import sniff_image

    info = sniff_image(data)
    if info is None or info.width is None or info.height is None:
        return
    expected = frame.geometry.model_visible
    if (info.width, info.height) != (expected.width, expected.height):
        raise SupervisionError(
            f"frame {frame.frame_id!r} is {info.width}x{info.height} but declares a "
            f"model-visible geometry of {expected.width}x{expected.height}: every "
            "coordinate the model emits would be miscalibrated"
        )


@contextmanager
def _rescue_slot(root: Path) -> Iterator[int]:
    # Lock the stable directory, not the inode that promotion replaces. Keep
    # compare-and-replace/unlink atomic with respect to other parents and sweeps;
    # no worker RPC or cloud operation runs under this lock.
    import fcntl

    directory_fd = os.open(root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        yield directory_fd
    finally:
        os.close(directory_fd)


def persist_rescue(
    root: Path, descriptor: RescueDescriptor, *, previous: RescueDescriptor | None = None
) -> Path:
    """Claim an empty inbox slot, or promote only our own provisional plan."""

    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / _RESCUE_FILE
    fd, temporary = tempfile.mkstemp(prefix=".rescue-", dir=root)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(fd, 0o600)
            stream.write(descriptor.to_canonical_json())
            stream.flush()
            os.fsync(fd)
        with _rescue_slot(root) as directory_fd:
            if previous is None:
                # Publish a complete file, never even briefly replacing an
                # interrupted winner's only record of its per-attempt lease.
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    raise SupervisionError(
                        "episode already has a pending rescue descriptor"
                    ) from None
                os.unlink(temporary)
            else:
                if load_pending_rescue(root) != previous:
                    raise SupervisionError("provisional rescue descriptor no longer owned")
                os.replace(temporary, path)
            os.fsync(directory_fd)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return path


def discard_rescue(root: Path, descriptor: RescueDescriptor) -> None:
    """Remove a descriptor whose every cleanup action was confirmed.

    The descriptor is the rescue INBOX: a sweep treats each ``rescue.json`` it
    finds as an episode that still owns cloud resources. A clean episode that
    left its descriptor behind would therefore be re-rescued on every sweep --
    harmless (``instance-absent``) but it makes the inbox a lie, and an operator
    auditing for leaks after a paid run needs "no descriptor" to mean "nothing
    to reclaim". Only the caller that HOLDS the confirmation (a cleanup result
    with ``rescue_required`` False, or a complete rescue aggregate) may call
    this; a missing file is not an error because two such callers may race.

    The directory is fsynced after the unlink for the same reason
    ``persist_rescue`` fsyncs after the rename: the removal must be durable
    before the caller reports the episode clean, or a crash could resurrect an
    already-retired obligation and terminate a successor's resources.
    """

    try:
        with _rescue_slot(root) as directory_fd:
            # A late sweep may have confirmed an earlier lease, not the
            # successor that now occupies the same episode directory.
            if load_pending_rescue(root) != descriptor:
                return
            os.unlink(root / _RESCUE_FILE)
            os.fsync(directory_fd)
    except FileNotFoundError:
        return


def load_pending_rescue(root: Path) -> RescueDescriptor | None:
    """Explicitly load one descriptor; importing or startup never scans."""

    path = root / _RESCUE_FILE
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise SupervisionError("rescue descriptor path is unsafe") from error
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
            raise SupervisionError("rescue descriptor ownership mode is unsafe")
        payload = os.read(fd, 1024 * 1024 + 1)
        if len(payload) > 1024 * 1024:
            raise SupervisionError("rescue descriptor is oversized")
    finally:
        os.close(fd)
    return RescueDescriptor.from_canonical_json(payload)


class RescueAggregate(ProtocolModel):
    descriptor_id: Digest
    receipts: tuple[CleanupReceipt, ...]
    cleanup_result_id: Digest
    complete: bool
    aggregate_id: Digest = ZERO_DIGEST

    @field_validator("receipts", mode="before")
    @classmethod
    def _freeze_receipts(cls, value: Any) -> Any:
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def _identify(self) -> "RescueAggregate":
        expected = canonical_digest(
            "adapter-rescue-aggregate-v1",
            self.model_dump(mode="json", exclude={"aggregate_id"}),
        )
        if self.aggregate_id not in (ZERO_DIGEST, expected):
            raise ValueError("rescue aggregate identity differs")
        object.__setattr__(self, "aggregate_id", expected)
        return self


async def run_rescue(
    descriptor: RescueDescriptor,
    *,
    secrets: tuple[ResolvedSecret, ...] = (),
    launch: Callable[[AdapterSelector], AdapterSupervisor] = AdapterSupervisor.launch,
) -> RescueAggregate:
    """Use a fresh exact worker and reconcile every declared cleanup action.

    ``secrets`` are the descriptor's ``secret_refs`` resolved by the caller at
    rescue time. They are handed to the worker on ``begin_rescue`` only -- the
    descriptor on disk never carries them -- because a cloud teardown needs a
    credential and the rescue worker, spawned with the stripped environment,
    has no other way to obtain one. A descriptor that declares no refs is
    rescued with an empty tuple exactly as before.
    """

    supervisor = launch(descriptor.selector)
    receipts: list[CleanupReceipt] = []
    try:
        handshake = await supervisor.handshake()
        if handshake != descriptor.handshake:
            raise SupervisionError("rescue worker handshake differs from persisted pins")
        begin = await supervisor._call_raw(
            "begin_rescue",
            BeginRescueParams(
                operation_id=f"rescue-begin-{descriptor.descriptor_id[:32]}",
                descriptor=descriptor,
                descriptor_id=descriptor.descriptor_id,
                episode_id=descriptor.episode_id,
                cleanup_plan_id=descriptor.cleanup_plan.cleanup_plan_id,
                selector_digest=canonical_digest("adapter-rescue-selector-v1", descriptor.selector),
                handshake_digest=canonical_digest(
                    "adapter-rescue-handshake-v1", descriptor.handshake
                ),
                secrets=secrets,
            ),
            AckResult,
            timeout=10.0,
        )
        assert isinstance(begin, AckResult)
        for action in descriptor.cleanup_plan.actions:
            # One action per call preserves each action's own timeout/attempt cap
            # and makes missing or duplicate receipts independently detectable.
            operation_id = f"rescue-{descriptor.descriptor_id[:16]}-{action.action_id}"
            result = await supervisor._call_raw(
                "cleanup",
                CleanupParams(
                    operation_id=operation_id,
                    cleanup_plan=descriptor.cleanup_plan,
                    action_ids=(action.action_id,),
                ),
                CleanupResult,
                timeout=action.timeout_ms / 1000 * action.max_attempts,
            )
            assert isinstance(result, CleanupResult)
            if len(result.outcomes) != 1 or result.outcomes[0].action_id != action.action_id:
                raise SupervisionError("rescue cleanup returned missing or duplicate outcomes")
            outcome = result.outcomes[0]
            receipts.append(
                record_cleanup(
                    descriptor.cleanup_plan,
                    outcome.action_id,
                    status=outcome.status,
                    evidence_code=outcome.evidence_code,
                    duration_ms=outcome.duration_ms,
                )
            )
        cleanup = aggregate_cleanup(descriptor.cleanup_plan, receipts)
        closed = await supervisor._call_raw(
            "close",
            CloseParams(
                operation_id=f"rescue-close-{descriptor.descriptor_id[:32]}",
                episode_id=descriptor.episode_id,
            ),
            AckResult,
            timeout=10.0,
        )
        assert isinstance(closed, AckResult)
        return RescueAggregate(
            descriptor_id=descriptor.descriptor_id,
            receipts=tuple(receipts),
            cleanup_result_id=cleanup.cleanup_result_id,
            complete=not cleanup.rescue_required,
        )
    finally:
        await supervisor.terminate()


def main() -> int:
    if len(sys.argv) >= 3 and sys.argv[1] == "--supervise":
        return supervise_worker(sys.argv[2:])
    print("adapter supervisor is an internal module", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
