"""Discovery and optional supervised gates for a headless ``lop exec`` run.

``exec`` is the harness's machine-driven entry point: a supervisor composes a
prompt, runs one turn, and parses NDJSON off stdout. Until this module that run
was also UNREACHABLE — it published no discovery record and served no control
socket — so a supervisor watching a sentinel drift had only process signals to
answer with, and a signal cannot say *"stop after this ``git push`` finishes"*.

This is the composition root that closes the gap, and it is deliberately the
SAME one the daemon's phone-started sessions use: an
:class:`~local_operator.session.runtime.serving.ServingSessionHandle` over the exec
session, wrapped in a :class:`~local_operator.session.runtime.server.RuntimeServer`
that publishes the record and serves the authenticated loopback socket. Nothing
here is a third ``SessionHandle`` implementation — the whole control vocabulary
(``steer``, ``abort``, ``cancel``, ``set_model``, ``set_effort``,
``approval_answer``, ``ask_answer``, ``stop``) is the one the phone daemon and
``lop attach`` already speak, so a supervisor written against either drives an
exec run with no new client.

Exec now publishes every ordinary session so a background team is discoverable
and attachable through the same TUI path as a terminal-owned conversation.
Short-lived records are deliberately ephemeral; durable outcomes belong to the
exec ledger, not discovery. Publication and gate installation are separate:
``supervised=False`` leaves the original headless gate untouched. Imports remain
function-local on the CLI path so parsing/help does not load the runtime stack.

**What ``--control`` changes about the run itself.** The owned handle installs
its own approval/ask gates (``ServingSessionHandle._install_gates``), replacing
the CLI's headless gate. A tool approval therefore PARKS for an attached
supervisor to answer — up to
:data:`~local_operator.session.runtime.serving.PENDING_REQUEST_TIMEOUT_S` — where
an ordinary headless exec denies instantly for want of a tty. That is the point
of the surface (a supervisor can now answer), but it is a real behavioural
difference, so it is opt-in with the flag and ``--yolo`` still short-circuits
it via ``auto_approve``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable, cast

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    from local_operator.session.runtime.server import RuntimeServer
    from local_operator.session.runtime.serving import ServingSessionHandle

logger = logging.getLogger(__name__)

#: The record's ``kind``. ``SessionRecord.kind`` already admitted ``"exec"``
#: before anything constructed one — this is the first producer of it, and it
#: is what lets a reader of ``lop sessions --json`` tell a supervised one-shot
#: apart from a terminal a human is sitting at.
EXEC_RECORD_KIND = "exec"


@dataclass
class ExecControl:
    """A live control surface bound to one foreground exec run.

    Held by the caller for exactly as long as the run: built before the prompt
    (so a supervisor can attach to the very first tool call) and closed in the
    run's teardown BEFORE the session is disposed — see :meth:`aclose` for why
    that ordering is load-bearing rather than tidy.
    """

    handle: "ServingSessionHandle"
    runtime: "RuntimeServer"
    session_id: str
    pid: int
    port: int
    record_path: str
    #: Whether this run's approval gates were actually replaced by the
    #: supervisor's (``exec --control``). Discovery is now published for every
    #: run, so the mode is no longer implied by the surface existing, and
    #: :attr:`endpoint_line` has to say which one the user is in.
    supervised: bool = True

    @property
    def endpoint_line(self) -> str:
        """The one line the run prints so a supervisor can find this session.

        Goes to STDERR at every call site, never stdout: stdout is the
        machine-readable payload stream (``--json``'s NDJSON, or the final
        assistant text), and a chrome line in it corrupts the only output the
        run has. Same rule ``headless_print`` states for progress chrome.

        The control KEY is deliberately absent. It lives in the record, mode
        0600 under a 0700 directory, and those permissions are the entire
        authorization model (see :mod:`.registry`): anything that can read the
        key is already the owning account. Printing it into a supervisor's log
        would move the credential somewhere the permissions do not reach, so
        the line names the record instead and the supervisor reads it there.

        The NOUN reports the mode, because the two are no longer the same
        thing. Publication was separated from gate installation, so this line
        is printed on every run — and printing ``control:`` for a run without
        ``--control`` tells the user, in the product's own vocabulary (it is
        the exact name of the flag they did not pass), that the supervised
        gate is installed. It is not: an unsupervised run keeps the headless
        deny gate. ``session:`` names what is actually true of every run, and
        ``control:`` is kept for the gated case a supervisor greps for.
        """
        label = "control" if self.supervised else "session"
        return (
            f"lop exec {label}: session_id={self.session_id} pid={self.pid} "
            f"port={self.port} record={self.record_path}"
        )

    async def aclose(self) -> None:
        """Announce the deliberate end, then tear the surface down.

        MUST run before the session is disposed. Two reasons, both observed
        rather than theoretical:

        1. ``announce_stop`` is what tells an attached supervisor the socket
           close it is about to see is a finished run and not a dropped
           connection — the same distinction ``RuntimeServer.announce_stop``
           documents for the TUI's ``/stop``. A supervisor that cannot make it
           has to treat every clean exit as a crash and retry the prompt.
        2. The runtime reads through the handle into the session on every
           heartbeat and every push. Disposing the session first leaves those
           reads racing a torn-down session for as long as teardown takes.

        Non-raising by contract: this runs in the run's ``finally``, and a
        control surface that fails to close must not change the run's exit
        code, which is the supervisor's actual result.
        """
        try:
            self.runtime.announce_stop()
        except Exception:  # noqa: BLE001 — announcing is best-effort courtesy
            logger.debug("exec control: stop announcement failed", exc_info=True)
        # READ BEFORE THE TEARDOWN DROPS EVERY CLIENT: whether an attached viewer
        # was going to carry a queued cwd move itself. See the hand-off below.
        viewer_follows = True
        try:
            follows = getattr(self.runtime, "cwd_move_viewer_follows", None)
            viewer_follows = bool(follows()) if callable(follows) else True
        except Exception:  # noqa: BLE001 — unknown leaves the request as it is
            logger.debug("exec control: could not read the cwd-move viewer", exc_info=True)
        try:
            # ``aclose_remote`` rather than ``aclose``, and the difference is the
            # whole reason this call site is in the change at all: ``aclose``
            # raises off the runtime's owning loop by design, and this teardown
            # runs on the SESSION's loop — which stopped being the runtime's loop
            # when the exec surface moved to ``start()``. The raise was wrapped,
            # so it was silent: teardown STARTED (``aclose`` requests the close
            # before raising) and nothing waited for it. Best-effort either way,
            # but the two are not the same best-effort.
            remote = getattr(self.runtime, "aclose_remote", None)
            if callable(remote):
                await cast(Callable[[], Awaitable[None]], remote)()
            else:  # pragma: no cover - a reduced host answering only the owner-loop form
                await self.runtime.aclose()
        except Exception:  # noqa: BLE001 — teardown must not fail the run
            logger.warning("exec control: runtime shutdown failed", exc_info=True)
        # THIS RUN'S END IS THE IDLE POINT A QUEUED CWD MOVE WAS WAITING FOR. An
        # exec host never goes idle while it is alive -- the turn ends and the
        # process leaves -- so a move its agent asked for ("handing off: ... the
        # next thing to start it starts it in the new directory") was left
        # ``queued`` under a dead owner, and the next engage booted in the OLD
        # directory. Publish it now, after the runtime's loop has stopped (its
        # move watcher is joined there, so this is the marker's only writer), and
        # only when nobody attached was going to follow: an adopting viewer moves
        # the session through the ``retiring`` frame of the runtime it engages
        # next, and that transaction is left exactly as it was.
        if not viewer_follows:
            publish = getattr(self.runtime, "publish_queued_cwd_move_at_stop", None)
            if callable(publish):
                publish()  # non-raising by its own contract
        # Deregister the handle's secret session as part of the same teardown.
        # ``ServingSessionHandle.dispose`` would do it, but this path never
        # disposes the handle — the run's owner disposes the session and the
        # process exits — so without this the socket-close backstop would be the
        # only revocation, and a supervisor that reuses the process would leave
        # descendants of a finished agent authorized (§2.1).
        try:
            self.handle.close_secret_registration()
        except Exception:  # noqa: BLE001 — teardown must not fail the run
            logger.debug("exec control: secret deregistration failed", exc_info=True)
        # The same teardown owes the effective-access listener the handle
        # installed at construction: undisposed, it would keep republishing the
        # finished run's band into a store nothing serves (PR #3427 R1-3).
        self.handle.close_access_listener()


async def start_exec_control(
    session: Any,
    *,
    cwd: str,
    yolo: bool = False,
    supervised: bool = True,
    resumed: bool = False,
    workstream: bool = False,
    supervisor_fd: int | None = None,
    require_saved_approval: bool = False,
) -> ExecControl:
    """Publish a record and serve the control socket for ``session``.

    ``start()``, NOT ``start_in_process`` — reversed deliberately, and this is
    the call site where the reversal is a trade rather than a free win. The
    earlier reading was: the exec session already lives on the caller's running
    loop, so a second loop on its own thread (what the TUI needs, because
    Textual owns its loop) forces every control request through a cross-thread
    hop for no benefit. The benefit is real and measured, though: in process,
    the listener, the welcome, ``ping`` and the heartbeat share the workload's
    loop, so one synchronous step of a turn parks the entire control plane at
    once. Measured on the audit's rig under a 50 s block with NO client
    attached: the record crossed into ``wedged`` at t=46.2 s and a fresh dial
    received no welcome within 15 s; with the serving plane on its own thread,
    welcome immediate, ``ping`` -> ``pong`` in 0.00 s, heartbeat never past
    14.2 s. A supervisor watching an ``lop exec --control`` run is exactly the
    surface that misreads the in-process shape as a dead run.

    The hop is not free and is not pretended to be: the registrations this
    surface needs are performed on the session's loop (see
    ``RuntimeServer._handle_call_on_session_loop``), so a cross-thread hop that
    the earlier reading called "for no benefit" is what buys a control plane
    the turn cannot park.

    The handle's boot value comes from the operator's saved
    ``tool_approval_mode`` for a SUPERVISED run (``--control``), exactly as
    ``spawn_owned_session`` seeds the same value for phone-started sessions.
    ``--yolo`` maps to ``auto_approve`` and — being an explicit flag on THIS
    run rather than a default in a file — pins ``approval_pinned``, so a later
    ``tool_approval_mode`` edit cannot re-arm the gate this run disabled. An
    un-flagged supervised run seeds ``auto_approve`` from the file AND keeps
    following it through ``attach_gate_config_watch`` — the promise the header
    makes, now true FROM THE FIRST DECISION: the watcher only delivers changes
    that happen after it subscribes (``ConfigWatcher._prime`` deliberately
    does not notify subscribers), so before this seed a ``tool_approval_mode:
    auto`` run parked its first write/exec call until the pending-request
    timeout denied it — the "User denied approval for 'bash'." incident on a
    run whose owner had set full-auto. An UNSUPERVISED run now reads the same
    mode for the SAME reason (2026-09-28 addendum): its decisions are made by
    the session's ORIGINAL headless gate, which reads ``tool_approval_mode``
    itself (``ConfigManager.tool_approval_decision``), so a handle seeded
    from anything else would report a posture the decisions do not have — the
    M1 hazard reversed. The value is a one-shot read (no gates, no watcher):
    the launch-time mode governs, exactly as a ``--yolo`` flag does.
    Without ``--yolo`` or ``auto`` a supervised run's gates park for an
    attached supervisor — the behavioural difference this module's header
    calls out.

    THE CONVERSATION'S OWN RECORDED CHOICE COMES FIRST (2026-10-23), ahead of
    the config read above: a resumed conversation that carries ``approvals.json``
    starts in the mode its human typed there, in BOTH directions. Without that
    the seed below would hand a resumed, deliberately-ungated conversation to
    the file, and the handle's own read of the same sidecar would disagree with
    the value it was constructed from — the M1 posture hazard this paragraph
    exists to prevent, one source over. ``--yolo`` still outranks both, because
    a flag on this run is narrower and newer than either.

    Imports are function-local by contract, not by habit: ``serving`` pulls the
    composition root and ``server`` pulls asyncio, and this package sits on the
    CLI startup path (see the module header and :mod:`.serving`).

    ``resumed`` is set by the runner from ``--resume``: the run opened an
    EXISTING conversation, so it inherits that conversation's outstanding work.
    An unsupervised one gets the ask surface WITHOUT the approval gates
    (``install_ask_surface``): its open asks, their deadline wakes and their
    owed response rows belong to the conversation, while a parked approval card
    has nobody to answer it here — which is also why ``sessions`` withholds
    ``--control`` from a resume worker.

    ``workstream`` is set by the runner from ``--workstream`` (what
    ``sessions spawn`` launches) and earns the same ask surface as ``resumed``,
    for a different reason: a spawned workstream is listed, retained,
    operator-visible work, and the only way its questions reach the operator's
    inbox without someone resuming it is a durable, queued ``ask`` of its own.
    Before this, a fresh spawn had no ``ask`` until its first resume, so a
    review/QA workstream that needed the operator could only guess or stop.
    Ephemeral spawns, plain ``lop exec`` and ``task`` subagents stay without
    one (the SA-D2 decision: nobody owns their queue), and the approval gates
    stay ``supervised``-only for the same reason as a resume worker's.
    """
    import asyncio

    from local_operator.config import ConfigManager
    from local_operator.harness.approval import (
        deliver_operator_cap_to,
        mint_operator_cap,
    )
    from local_operator.paths import config_dir
    from local_operator.session.runtime.server import (
        RuntimeServer,
        hold_unreachable_cwd_move_at_boot,
    )
    from local_operator.session.runtime.serving import (
        ServingSessionHandle,
        attach_display_config_watch,
        attach_gate_config_watch,
        attach_language_config_watch,
    )

    loop = asyncio.get_running_loop()
    config_directory = config_dir()
    # THE GATE'S BOOT VALUE, read at t0 rather than left to the watcher — read
    # for BOTH seats since the 2026-09-28 addendum: a supervised run (whose
    # gates then keep following the file) and an unsupervised run (whose
    # decisions come from the same key at the original gate's construction).
    #
    # ``attach_gate_config_watch`` (below) subscribes the handle to FUTURE
    # ``tool_approval_mode`` changes only — ``ConfigWatcher._prime`` does not
    # notify subscribers about the state it starts from — so seeding
    # ``auto_approve`` from ``--yolo`` alone made a config-``auto``
    # ``--control`` run ASK from its first decision, and a headless run has
    # nobody to ask: the call parked for PENDING_REQUEST_TIMEOUT_S and was
    # denied, with the transcript blaming a user who was never consulted.
    # Mirrors ``spawn_owned_session`` exactly (same key, same default, same
    # degrade-to-ask) for the runs whose decisions this handle's gates make,
    # and those runs keep FOLLOWING the file afterwards.
    #
    # An UNSUPERVISED run seeds from the same read, REVERSING the earlier M1
    # reasoning on purpose (2026-09-28 addendum). That note held while the
    # session's ORIGINAL headless gate was built from ``--yolo`` alone and never
    # read the file: seeding this handle then changed no decision while making
    # ``/approvals`` report a posture the deciding gate did not have. The gate
    # now reads the key at its own construction
    # (``ConfigManager.tool_approval_decision``), so the identical hazard
    # exists in the OPPOSITE direction if this handle keeps the flag's value —
    # the report would say ask while the decisions auto-approve.
    # Unsupervised still differs where it always did: no gates installed, no
    # config watcher, so its value is a one-shot read rather than a follower.
    # One read, mirrored at both seats, keeps gate and posture equal — except
    # for a config edit landing BETWEEN the two reads (session build, then
    # control start, seconds apart), which can disagree briefly; named rather
    # than overstated (review R1-4).
    auto_approve = yolo
    implicit_local_approval_id = None
    if not yolo:
        # THE CONVERSATION'S OWN RECORDED CHOICE OUTRANKS THE MACHINE DEFAULT
        # (2026-10-23), and it is consulted HERE as well as in the handle
        # because this value is what the handle is CONSTRUCTED with: a resumed
        # conversation told to start ungated must not park its first card while
        # waiting for a delivery. The read is the same sidecar the handle reads
        # in ``_adopt_persisted_approval_override`` — that one then finds this
        # value already adopted and agrees with it, which is the point (gate and
        # posture equal, one read).
        transcript = getattr(session, "transcript", None) or getattr(session, "_transcript", None)
        directory = getattr(transcript, "directory", None)
        override: str | None = None
        if directory is not None:
            from pathlib import Path

            from local_operator.session.approval_policy import read_override

            if isinstance(directory, Path):
                override, _warning = read_override(directory)
        if override is not None:
            auto_approve = override == "auto"
        else:
            try:
                config = ConfigManager(
                    config_dir=config_directory, require_saved_approval=require_saved_approval
                )
                session_id = str(session.session_id)
                auto_approve, implicit = config.tool_approval_decision(session_id)
                if implicit:
                    implicit_local_approval_id = session_id
            except Exception:  # noqa: BLE001 — a missing/odd config means "ask", never a crash
                logger.debug("could not read tool_approval_mode; defaulting to ask", exc_info=True)
                auto_approve = False
    # THE QUEUED ENGINE MUST BE ON (review round 1, MINOR-1 / QA Q1). With the
    # operator's kill switch (``LOP_ASK_NONBLOCKING=0``) the queue does not exist
    # at all, so an ask surface here could only advertise a tool whose single
    # outcome is the refusal — beside a prompt describing the BLOCKING call. That
    # is the prompt/tool mismatch this PR removes, inverted, and ``main``
    # advertised no ``ask`` on this arm either. The handler itself stays as
    # belt-and-braces for a host that installs the surface directly.
    from local_operator.asks import policy

    # ``workstream`` joins ``resumed`` here: see the docstring. Notify is NOT
    # widened with it — agent workstreams still withhold ``notify`` (session.py).
    install_ask_surface = not supervised and (resumed or workstream) and policy.enabled()

    handle = ServingSessionHandle(
        session,
        loop,
        cwd=cwd,
        # ``--yolo`` wins both ways: it approves inline (``auto_approve``) and,
        # being an explicit flag on this run rather than a file value, it pins
        # (``approval_pinned``) — so a later config edit cannot re-arm a gate
        # the flag disabled. Without it both seats take the same file read:
        # a SUPERVISED run keeps following the file through the watcher; an
        # unsupervised run's value is that one-shot read (see above).
        auto_approve=auto_approve,
        approval_pinned=yolo,
        implicit_local_approval_id=implicit_local_approval_id,
        install_gates=supervised,
        install_ask_surface=install_ask_surface,
        # Declared so the §6 registration's store-existence check and the
        # registration itself share this run's root (MINOR-3).
        config_dir=config_directory,
    )
    if supervised:
        attach_gate_config_watch(handle, config_directory)
    # EVERY run publishes a record and folds for any viewer that dials it
    # (discovery is no longer a supervised-only surface), so every run follows
    # ``display.*`` writes: a viewer must not fold with flags frozen at this
    # process's boot (design review round 1 on #1746, D1).
    attach_display_config_watch(config_directory)
    # The same reason for the viewer copy: a run outlives a language switch.
    attach_language_config_watch(config_directory)
    # The ``stop`` control op (and therefore `lop stop`, which can now see this
    # run because it publishes a record) reaches ``request_stop`` -> this hook.
    # Without one the handle falls back to disposing in place, UNDER the prompt
    # that is still running — a torn session mid-turn. Aborting instead ends
    # the turn, so the run returns through its own teardown and the surface is
    # closed and unpublished in the ordering :meth:`ExecControl.aclose` owns.
    handle.on_stop_requested = lambda: session.abort("stopped by supervisor")
    # THE SUPERVISOR CREDENTIAL (stage E, design §2.4 source 2). A supervised run
    # MINTs its own capability and hands it UP the descriptor the supervisor
    # opened, so a supervisor can answer the cards this run parks — the one thing
    # it could not do before, while it could already deny them.
    #
    # MINTED HERE and not by the supervisor, deliberately: the capability is the
    # RUNTIME's, and a value the supervisor chose would have to travel INTO this
    # process on a channel the model can read (argv, the environment, a file) to
    # be held here. Minting locally and writing upward means the only copy that
    # exists on disk is this process's memory, and the supervisor's copy arrives
    # over a descriptor that is gone before any tool subprocess exists.
    #
    # ``None`` when no descriptor was handed over — an unsupervised run, or a
    # supervisor that only wants to deny — and the runtime then holds no
    # capability at all, which is the fail-closed state ``admit_increasing``
    # already documents.
    capability = mint_operator_cap() if supervisor_fd is not None else None
    # A MOVE THAT DID NOT HAPPEN IS SAID BEFORE THE RUN'S PROMPT. A resume whose
    # recorded handoff named a directory that is gone was started in the old one
    # (``exec_session.resume_start_cwd`` withdrew the publication); the caller
    # runs its prompt as soon as this function returns, so the hold is journalled
    # here — awaited, on the session's loop, before the surface starts — instead
    # of by the move watcher's first tick, which raced that prompt's first
    # request and lost (agent review round 1, MAJOR-1). Same call, same reason,
    # as ``process.amain``. Never raises; a run with no marker pays one read.
    await hold_unreachable_cwd_move_at_boot(handle, str(getattr(session, "session_id", "") or ""))
    runtime = RuntimeServer(handle, kind=EXEC_RECORD_KIND, operator_cap=capability)
    runtime.start()
    # THIS WAIT IS THE ONE C2 EXISTS FOR. The two fields read below — the
    # listener's port and the record path a supervisor is handed — are stamped
    # on the runtime's own thread, so reading them straight after ``start()``
    # reads the constructor's ``port=0`` and may name a file nothing has written
    # yet: an endpoint line the supervisor cannot use, for the one purpose that
    # line has. A bind that failed releases the latch too, and here that is a
    # FATAL answer rather than a degraded one — ``maybe_start_exec_control``
    # documents the contract: continuing without the surface hands the
    # supervisor an agent it cannot stop while reporting success.
    if not await runtime.wait_until_published():
        # CLOSE WHAT WE STARTED BEFORE RAISING. ``start()`` has already put a
        # thread, a loop and (on the timeout path) a still-running boot prologue
        # behind the caller who is about to fail this run; raising alone leaves
        # all three behind a decision that says the surface is unusable, which is
        # the opposite of what that answer means.
        #
        # ``aclose_remote`` rather than ``close``, and the difference is this
        # call site's whole problem: this runs on the SESSION's loop, and
        # ``close`` is a bounded SYNCHRONOUS join — a cross-thread wait on the
        # loop every other part of this change exists to keep free (review round
        # 1, D-5). ``aclose_remote`` awaits the same bounded join through a
        # thread hop, which is the spelling ``process._clean_exit`` already uses
        # for the same teardown.
        #
        # THE FALLBACK IS THE SAME SHAPE AS THE THREE SIBLING SITES (review
        # round 2, MINOR-2). Calling ``aclose_remote`` directly made a reduced
        # host — one answering only the owner-loop ``aclose`` form — raise
        # ``AttributeError`` out of a failure path, REPLACING the RuntimeError
        # this contract is written on, so the supervisor would be told an
        # attribute is missing instead of that the surface never published.
        remote = getattr(runtime, "aclose_remote", None)
        if callable(remote):
            await cast(Callable[[], Awaitable[None]], remote)()
        else:  # pragma: no cover - a reduced host answering only the owner-loop form
            await runtime.aclose()
        if supervisor_fd is not None:
            # The descriptor is closed even though nothing was written to it, for
            # the reason the upward handoff closes on every path: a supervisor
            # whose run failed must see its read END (an EOF) rather than wait out
            # its own timeout on a descriptor this process still holds.
            import os

            try:
                os.close(supervisor_fd)
            except OSError:  # pragma: no cover — already closed
                logger.debug("exec control: supervisor descriptor already closed")
        raise RuntimeError(
            "the exec control surface was asked for but the runtime never "
            "published its record; the run cannot be supervised"
        )
    record = runtime.record
    if supervisor_fd is not None and capability is not None:
        # THE WRITE IS THE LAST STEP, after the record is published, and the order
        # is the contract rather than tidiness: a supervisor that receives the
        # capability before it can read the endpoint line would hold a credential
        # for a pid it does not know yet, and the endpoint line is what names the
        # pid ``remember_operator_cap`` is keyed by. It also means the descriptor
        # is closed here — before this function returns and therefore before the
        # session runs a single tool — which is what keeps it out of every later
        # child's table.
        deliver_operator_cap_to(supervisor_fd, capability)
    return ExecControl(
        handle=handle,
        runtime=runtime,
        session_id=record.session_id,
        pid=record.pid,
        port=record.control_port,
        # The file this run ACTUALLY published, read off the runtime rather than
        # recomputed from a second `config_dir()` read: the record's directory
        # is fixed when the runtime starts, but `_serve` yields at
        # `asyncio.start_server` before it builds the publisher, so a config dir
        # that moves during that window makes a recomputed path name a
        # `<pid>.json` no runtime wrote — and this path is the correlation
        # handle a supervisor is handed (QA round 2, Q2).
        record_path=str(runtime.record_path),
        supervised=supervised,
    )


async def maybe_start_exec_control(
    session: Any,
    *,
    enabled: bool,
    cwd: str,
    yolo: bool = False,
    resumed: bool = False,
    workstream: bool = False,
    supervisor_fd: int | None = None,
) -> ExecControl | None:
    """Start the surface when asked, disposing the session if it cannot start.

    Shared by both headless entry points — the foreground ``exec`` runner and
    the detached ``exec_worker`` — so ``--control`` means exactly one thing on
    either side of the ``--background`` process boundary.

    A failure here is FATAL rather than degraded, and that is the whole reason
    this wrapper exists. ``--control`` is a supervisor saying "I need to be able
    to steer and cancel this run"; continuing without the surface would give it
    an agent it cannot stop, while reporting success. The session is disposed
    first because it is already built by this point, and re-raising past a live
    session would leak its claim and its provider connections.
    """
    if not enabled:
        return None
    try:
        return await start_exec_control(
            session,
            cwd=cwd,
            yolo=yolo,
            resumed=resumed,
            workstream=workstream,
            supervisor_fd=supervisor_fd,
        )
    except BaseException:
        try:
            await session.dispose()
        except Exception:  # noqa: BLE001 — the start failure is the real error
            logger.debug("exec control: dispose after failed start failed", exc_info=True)
        raise
