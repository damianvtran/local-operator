"""Run the mobile daemon: ``lop mobile serve`` lands here.

Foreground by design — supervision belongs to launchd (the LaunchAgent this
repo's installer writes) or a developer's terminal, never to a self-daemonizing
double-fork. The runner resolves the password, binds loopback, starts the
record scanner, and serves until SIGTERM.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from typing import Any

from local_operator import supervisors
from local_operator.logger import configure_console_logging, quiet_wire_clients
from local_operator.mobile.auth import load_password, store_description
from local_operator.mobile.daemon import (
    DEFAULT_PORT,
    MobileDaemon,
    SessionTable,
    build_app,
)
from local_operator.procstate import install_loop_signal_handlers

logger = logging.getLogger(__name__)

#: Bounded graceful shutdown timeout passed to ``uvicorn.Config`` for the
#: mobile relay daemon. Active SSE streams are woken synchronously when
#: shutdown starts; this bound prevents Python 3.12's
#: ``asyncio.Server.wait_closed()`` from deadlocking if a client socket stalls.
MOBILE_GRACEFUL_SHUTDOWN_TIMEOUT_S = 3


def _build_mobile_uvicorn_server(config: Any, daemon: Any) -> Any:
    """Wrap ``uvicorn.Server`` so ``SIGTERM``/``SIGINT`` wakes mobile SSE streams first.

    ``uvicorn.Server.capture_signals()`` installs its own ``SIGTERM``/``SIGINT``
    handler while ``server.serve()`` runs, entering ``shutdown()`` directly
    before ``amain``'s ``stop`` event fires. Calling ``daemon.begin_shutdown()``
    at the top of ``shutdown()`` guarantees all four mobile SSE routes drain
    immediately before ``_wait_tasks_to_complete()``.
    """
    import uvicorn

    base = uvicorn.Server
    if not isinstance(base, type):
        return base(config)

    class _MobileServer(base):  # type: ignore[misc,valid-type]
        async def shutdown(self, sockets: Any = None) -> None:
            begin = getattr(daemon, "begin_shutdown", None)
            if callable(begin):
                begin()
            await super().shutdown(sockets=sockets)

    return _MobileServer(config)


#: Steady-state immutable modules imported before ``freeze_startup_heap()`` so
#: their module/class/function/schema objects move into CPython's permanent
#: generation instead of being traversed on every Gen-2 GC cycle. Mutable
#: runtime caches (``SessionTable``, ``MobileDaemon``, ``SharedProjectRegistry``,
#: ``models_memo``) are intentionally allocated AFTER the freeze.
_STEADY_STATE_PREIMPORTS: tuple[str, ...] = (
    "httpx",
    "pydantic",
    "uvicorn",
    "local_operator.session.attention",
    "local_operator.resume",
    "local_operator.mobile.durable",
    "local_operator.mobile.projection",
    "local_operator.mobile.push_worker",
    "local_operator.mobile.push_transport",
    "local_operator.mobile.install",
    "local_operator.tunnels.request_log",
    "local_operator.notifications.items",
    "local_operator.team_bridge.connector.install",
)


def _preimport_steady_state_modules() -> None:
    """Import steady-state immutable modules before ``freeze_startup_heap()``."""
    import importlib

    for module_name in _STEADY_STATE_PREIMPORTS:
        try:
            importlib.import_module(module_name)
        except Exception:  # noqa: BLE001 — optional module must never fail boot
            logger.debug("mobile startup pre-import skipped for %s", module_name, exc_info=True)


async def amain(port: int = DEFAULT_PORT) -> int:
    # The mobile daemon is another long-running serving loop: its request
    # handlers share the GIL with snapshot and attention reads, so it uses the
    # same shorter interactive slice as serve and the session runtime.
    from local_operator.gil_tuning import tune_interactive_switch_interval

    tune_interactive_switch_interval()

    # The daemon's stderr IS its log file: the LaunchAgent this repo installs
    # points StandardOutPath and StandardErrorPath at log_dir()/mobile.log. So
    # this process has to own that stream, because unconfigured it inherits
    # whatever a dependency's `basicConfig` installed — the MCP client's is
    # `level=INFO` — and one record per HTTP request is what filled the relay
    # log with hundreds of thousands of unusable lines.
    #
    # The wire-client pin is called explicitly rather than left to
    # `configure_console_logging`: that function quietens those libraries only as
    # a side effect of the level it is given, so a future call here with
    # `level=INFO` (a reasonable-looking change, since a daemon's own records are
    # what a reader wants) would silently restore the flood.
    configure_console_logging()
    quiet_wire_clients()
    # The push worker's one INFO line per wire attempt is the ONLY local record
    # of what this machine pushed (the 2026-11-15 audit found 0 push lines here
    # and had to reconstruct 17 pushes from the attention store). The root
    # floor above is WARNING, so that one logger is raised explicitly; its only
    # INFO record is that line, roughly one per push.
    logging.getLogger("local_operator.mobile.push_worker").setLevel(logging.INFO)
    # Before anything opens a descriptor in volume: launchd starts this job at a
    # 256-descriptor soft limit, which a busy phone plus sessions can exhaust
    # (the "Asleep / Not answering" + sqlite "unable to open database file"
    # report). See `mobile/fdlimit.py` for the cap and why it is in-process.
    from local_operator.mobile import fdlimit, log_collapse

    # If the limit is reached anyway, asyncio's accept loop logs a traceback on
    # every wakeup (~7 MB/s measured): one copy per minute plus a count instead.
    log_collapse.install("asyncio")
    limits = fdlimit.raise_soft_limit()
    fdlimit.record(limits)
    if limits["before"] != limits["soft"]:
        logger.info(
            "raised open-file soft limit from %s to %s (hard %s)",
            limits["before"],
            limits["soft"],
            limits["hard"] if limits["hard"] is not None else "unlimited",
        )
    password = load_password()
    if not password:
        # First-run is an operator action, not a silent default: the daemon
        # refuses to bind unauthenticated rather than guess a password.
        #
        # WHICH COMMAND THIS NAMES DEPENDS ON THE HOST (audit A23). `lop mobile
        # install` supervises the daemon through launchd, systemd --user or Task
        # Scheduler, and a host that has none of those — a container, OpenRC/
        # Alpine, a Linux without systemd — refuses it outright
        # (``supervisors.no_supervisor_error``). Telling that operator to run it
        # names a command that cannot work, so this branches on the same
        # discovery the installer uses. ``store_description()`` is the other
        # half: the answer used to be "the Keychain" on every platform, which
        # is one of the three stores this now picks between.
        if supervisors.supervisor() is None:
            print(
                "no mobile password set, and this host has no user service "
                "supervisor, so `lop mobile install` cannot run here. Run "
                f"`lop mobile password` to store one in {store_description()}, "
                "then run the daemon in the foreground with `lop mobile serve` "
                "(or set LOP_MOBILE_PASSWORD).",
                flush=True,
            )
        else:
            print(
                "no mobile password set. Run `lop mobile install` (it stores "
                f"the password in {store_description()}), or set "
                "LOP_MOBILE_PASSWORD first.",
                flush=True,
            )
        return 2

    # A SECOND daemon on the same machine must never dial registrants: each
    # admits at most one daemon connection, so a secondary dial would evict
    # the production daemon's live bridge mid-session. LO_MOBILE_NO_DIAL=1
    # runs this instance as a read-only observer (list + durable routes only)
    # — the mode benchmark and diagnostic daemons use.
    dial = os.environ.get("LO_MOBILE_NO_DIAL", "").strip().lower() not in ("1", "true", "yes")
    # Pre-import steady-state immutable modules (``AttentionStore``, ``resume``,
    # ``durable``, ``projection``, ``push_worker``, ``pydantic``, ``httpx``,
    # ``uvicorn``) and freeze them into CPython's permanent generation BEFORE
    # allocating mutable runtime state (``SessionTable``, ``MobileDaemon``,
    # ``SharedProjectRegistry``, ``models_memo``). See ``local_operator.gc_policy``.
    _preimport_steady_state_modules()
    try:
        from local_operator.gc_policy import freeze_startup_heap

        freeze_startup_heap()
    except Exception:  # noqa: BLE001 — collector policy must never fail boot
        logger.debug("startup GC freeze unavailable", exc_info=True)

    # Push/ack-sync S7: arm the cloud push lane only when this machine has a
    # Radient tunnel — its login is the credential and its id the `computer`
    # handle (agent-server docs/SESSION-PUSH.md §1, §4.3). No tunnel → `None`,
    # which is exactly the pre-S7 daemon. An observer (no-dial) daemon never
    # arms it: a second process emitting for the same computer would double
    # every push and race the production daemon's worker cursors.
    from local_operator.mobile.push_transport import build_push_lane
    from local_operator.paths import config_dir as _push_config_dir

    # The push's "N conversations need you" is the LISTING's unread count —
    # the number the phone's badge shows — read from this table, which the
    # daemon below adopts. Both lane paths (start and late tunnel) get it;
    # without it the worker fell back to a lifetime store census and the
    # 2026-11-14 banner read "47502 conversations need you".
    table = SessionTable()
    unread_count = table.listing_unread_count
    push_lane = build_push_lane(_push_config_dir(), unread_count=unread_count) if dial else None
    if push_lane is not None:
        logger.info("mobile push armed for tunnel %s", push_lane.transport.computer)
    # The factory lets the scan arm the lane when `lop tunnel create` runs after
    # this daemon started; an observer gets none, for the reason above.
    daemon = MobileDaemon(
        port=port,
        password=password,
        dial_registrants=dial,
        push_lane=push_lane,
        push_lane_factory=(
            (lambda: build_push_lane(_push_config_dir(), unread_count=unread_count))
            if dial
            else None
        ),
        table=table,
    )
    # Follow ``display.*`` writes made by other processes (design review round 1
    # on #1746, D1/D2): the daemon's durable folds read the process-cached
    # display flags, and without this subscriber a running daemon keeps the
    # value from its first read until a restart.
    daemon.watch_display_settings()
    # Repaint open stopped-conversation screens when `asks.lapsed_visible_for`
    # changes; live sessions republish on their own (decision D9).
    daemon.watch_ask_visibility()
    if not dial:
        logger.warning("mobile daemon running in no-dial observer mode")
    raw_app = build_app(daemon)
    # Bounded, redacted per-request log beside mobile.log (`tunnels/request_log.py`):
    # the evidence for "phone says Not answering while this Mac looks healthy".
    from local_operator.mobile.install import request_log_path
    from local_operator.tunnels.request_log import RequestLog

    request_log = RequestLog(request_log_path())
    app = request_log.middleware(raw_app, skip=frozenset({"/healthz"}))

    import uvicorn

    config = uvicorn.Config(
        app,
        host="127.0.0.1",  # THE security invariant: loopback only, always.
        port=port,
        log_level="warning",
        # SSE holds connections open for the phone's whole session; uvicorn's
        # default keepalive timeout would reap them between events.
        timeout_keep_alive=75,
        timeout_graceful_shutdown=MOBILE_GRACEFUL_SHUTDOWN_TIMEOUT_S,
    )
    server = _build_mobile_uvicorn_server(config, daemon)

    scanner = asyncio.ensure_future(daemon.scan_loop())
    # Warm the shared project registry (matching ``lop serve``) and the model
    # sheet memo fire-and-forget at mobile daemon boot so the first phone
    # ``/api/notifications``, ``/api/projects``, and ``/api/models`` requests
    # never pay a multi-second cold parse on the user's click.
    from local_operator.paths import config_dir as _config_dir

    try:
        from local_operator.notifications.items import warm_shared_project_registry

        warm_shared_project_registry(_config_dir())
    except Exception:  # noqa: BLE001 — warm failure must never prevent serve boot
        logger.debug("mobile startup project registry warm skipped", exc_info=True)
    models_warm: asyncio.Future[object] | None = None
    try:
        models_memo = getattr(getattr(raw_app, "state", None), "models_memo", None)
        if models_memo is not None and callable(getattr(models_memo, "warm", None)):
            models_warm = models_memo.warm()
    except Exception:  # noqa: BLE001 — warm failure must never prevent serve boot
        logger.debug("mobile startup models warm skipped", exc_info=True)
    # THE TEAM BRIDGE RECEIVER CATCH-UP, the mobile daemon's share of "every
    # surface": this daemon is its own process (it never boots `lop serve`'s
    # lifespan), and a machine driven only from the phone must still place the
    # receiver. The shared helper — same guards, same lock — scheduled, so the
    # supervisor calls never delay the bind.
    from local_operator.team_bridge.connector.install import catch_up_at_surface_start

    bridge_catch_up = asyncio.ensure_future(
        catch_up_at_surface_start(_config_dir(), surface="mobile")
    )

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    # `loop.add_signal_handler` is Unix-only, and the Windows Proactor loop's
    # inherited stub raises NotImplementedError — which escaped `amain` and
    # killed the relay at startup, before it could bind. The helper falls back
    # to `signal.signal` there. `lop mobile serve` is the ONLY supported way to
    # run this daemon off macOS (`lop mobile install` refuses), so this is the
    # difference between the relay working on Windows and not existing.
    install_loop_signal_handlers(loop, {signal.SIGTERM: stop.set, signal.SIGINT: stop.set})

    serve_task = asyncio.ensure_future(server.serve())
    stop_task = asyncio.ensure_future(stop.wait())
    done, _pending = await asyncio.wait(
        {serve_task, stop_task}, return_when=asyncio.FIRST_COMPLETED
    )
    if stop_task in done:
        daemon.begin_shutdown()
        server.should_exit = True
        await serve_task
    scanner.cancel()
    if models_warm is not None and not models_warm.done():
        models_warm.cancel()
    # Never awaited past shutdown: a sync still in its thread finishes on its
    # own (it is idempotent and lock-guarded); the task is only released.
    bridge_catch_up.cancel()
    return 0


def main(port: int = DEFAULT_PORT) -> int:
    try:
        # The backoff loop: at the descriptor limit the stdlib accept path spins
        # a core and floods the log (see `mobile/accept_backoff.py`).
        from local_operator.mobile.accept_backoff import loop_factory

        return asyncio.run(amain(port), loop_factory=loop_factory)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    # Linux comm axis: the LaunchAgent/unit names the IMAGE on macOS and this
    # daemon's `comm` has to be set by the process itself there (see
    # :func:`procname.brand_this_process`; a no-op on macOS).
    from local_operator import procname

    procname.brand_this_process()
    # ``python -m local_operator.mobile.service`` is what the LaunchAgent
    # runs: re-entering the installed package means an upgrade changes what
    # the supervised process runs with no reinstall step.
    import argparse

    parser = argparse.ArgumentParser(prog="lop mobile serve")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    raise SystemExit(main(parser.parse_args().port))
