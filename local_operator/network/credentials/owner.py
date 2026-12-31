"""The owner's half: refresh here, hand back a bearer, and nothing else.

THE SAFETY ARGUMENT IS STRUCTURAL (design §0, R14): the refresh never moves.
:class:`MeshCredentialBroker` calls the owner's own
``AuthStore.get_oauth_access(..., read_only=True)``, whose chain is ``_resolve`` →
``_ensure_oauth_fresh`` — so every defence that already protects the owner's own
sessions applies unchanged:

* the per-process ``asyncio.Lock`` (``_refresh_lock_for``),
* the cross-process SQLite lease (``_try_refresh_lease`` / ``AUTH_REFRESH_LEASE_MS``),
* the write-ahead send marker (``send_unconfirmed``),
* the dead-grant tombstone (``CredentialInvalidError``).

That is why ONE long-lived event loop is not a nicety. ``asyncio.Lock`` binds to
the loop that first uses it, so a handler that called ``asyncio.run`` per request
(build plan §7 unsafe item 5, and the shape ``relay.py`` itself uses elsewhere for
short work) would hand the store a DIFFERENT lock on the second request: two
peers asking at once would then each take their own lock, both would POST the same
rotating refresh token, and the loser's token is dead. The loop is created once
here and every request is submitted to it with
:meth:`_BrokerLoop.submit`.

WHO IS ASKING IS THE TRANSPORT'S ANSWER, NEVER THE FRAME'S (review round 1, F1).
A ``PeerLink`` exists only after a handshake that proved the far end holds the
private key its member row names, so ``link.device_id`` is authenticated; every
field inside a frame is whatever the sender chose to write. The first version took
``frame["from_device"]`` as the caller, and a stranger that named the owner's own
id was served, allowed a forced refresh, and rewrote the owner's holder list on
disk. So :meth:`MeshCredentialBroker._caller` reads the link, treats
``from_device`` as an ASSERTION that must agree with it, and refuses a mismatch as
``identity_mismatch``. The same rule covers the credential itself: the login
served is the one the OWNER'S placement entry names, never the frame's
``provider`` field, or a holder of one key could be served another.

THE SHARING LIST IS READ FROM DISK ON EVERY REQUEST (F2). The CLI's ``revoke`` runs
in another process, so a copy loaded at relay start kept serving a revoked device
until the relay restarted, and saving that copy later wrote the revoked device
back. The broker holds no document; :meth:`MeshCredentialBroker._document` loads
one per request, and a peer's document reaches disk only through
``placement.merge_from_peer`` (load, merge and save under the lock). Revocation
latency is therefore the life of a grant ALREADY lent, bounded by ``grant_ttl_s``.

WHAT A REPORT FROM A PEER MAY DO — and what it must never do (finding 8). A peer's
401 arrives as ``credential_report``, and the tempting implementation is to run
the owner's ``rotate_sibling`` on it. That would be a catastrophic default:
``rotate_sibling`` calls ``disable_credential(failing.id, cause="invalidated-token")``
on an invalidated-token error, so ONE bad 401 observed by ONE borrower would
soft-delete the operator's login on EVERY device — exactly the failure the
requirement exists to prevent. So a report may, at most:

* record a MODEL-FAMILY-scoped quota block for a ``quota`` failure, through the
  owner's own ``block_credential`` — never account-wide, never longer than
  ``REMOTE_QUOTA_BLOCK_MAX_MS`` whatever the peer claims, and at most once per
  holder per credential per ``REPORT_BLOCK_MIN_INTERVAL_S`` (F3: one account-wide
  report with a huge retry time locked the owner out of its own login for an hour);
* provoke AT MOST ONE coalesced owner-side refresh per credential per
  ``REPORT_REFRESH_MIN_INTERVAL_S``, through ``_ensure_oauth_fresh``, so a stale
  borrower can ask the owner to try — and the owner decides. The window is per
  SIGN-IN of that credential, not per row (#3616 QA follow-up): a row keeps its id
  across a re-sign-in, so a window keyed on the id alone swallowed the first report
  about material the operator had just replaced (see :meth:`_login_material`);
* and nothing else. ``rotate_sibling``, ``disable_credential`` and
  ``delete_credential`` are never reachable from this module, and
  ``tests/unit/network/test_credentials_owner.py`` proves it with a fixture in which
  a ``rotate_sibling`` WOULD find and disable the row.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import logging
import os
import secrets
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence

from local_operator.network.credentials import github as github_app
from local_operator.network.credentials import placement as placement_mod
from local_operator.network.credentials.client import MeshCredentialClient
from local_operator.network.credentials.forge import dispatch as forge_dispatch
from local_operator.network.credentials.github_source import NamedExecutor, SourceBusy
from local_operator.network.credentials.messages import (
    render_repair_notice,
    repair_command,
)
from local_operator.network.credentials.placement import PlacementDocument
from local_operator.network.credentials.repair import REPAIR_FAILURES
from local_operator.network.credentials.types import (
    BROKER_ERROR_REASONS,
    FORGE_KINDS,
    QUOTA_REASON_HOLDER_EXCLUDED,
    QUOTA_REASON_POOL_DEPLETED,
    BrokerError,
    CredentialPlacementEntry,
    CredentialRef,
    Grant,
    GrantScope,
    device_bound_refusal,
    is_device_bound_provider,
    is_forge_key,
    is_mcp_key,
    mcp_url_from_key,
    peer_affinity,
    peer_credential_ids,
    peer_int,
    synthetic_credential_id,
)
from local_operator.providers.account_selection_trace import SelectionExplanation

if TYPE_CHECKING:  # the store is imported lazily (_auth_store_instance)
    from local_operator.providers.auth_store import QuotaEligibility

logger = logging.getLogger("local_operator.network.credentials.owner")

#: How long a second asker joins an in-flight resolve for the same key. Short on
#: purpose: it exists to catch the CONCURRENT case (several provider calls in one
#: turn, or two peers asking at the same instant, arriving within a scheduler
#: tick), not to make a caller wait for a slow one. A joiner whose window expires
#: resolves itself, and the store's own per-credential lock is what then keeps the
#: two from POSTing twice.
JOIN_WINDOW_S = 0.25

#: How long the handler waits for the loop before answering "did not finish".
#: BELOW the deadline registered for ``net_broker`` in
#: ``network/credentials/__init__.py`` (``BROKER_OP_DEADLINE_S``, 75 s): the relay's
#: own deadline would otherwise fire first and the peer would get the relay's
#: generic sentence instead of the broker's specific one.
HANDLER_WAIT_MARGIN_S = 20.0

#: The floor between two owner-side refreshes provoked by a PEER's report, per
#: SIGN-IN of a credential (``_login_material``; #3616 QA follow-up). The design's
#: number (§2.3: "at most one coalesced owner-side refresh per credential per 5
#: min"). A report is the cheapest way for a borrower to make the owner spend a
#: POST, so it is the one path that needs its own rate limit rather than relying on
#: the token's freshness.
REPORT_REFRESH_MIN_INTERVAL_S = 300.0

#: The longest block a PEER'S quota report may write on the owner's row, whatever
#: ``retry_after_ms`` it claims. The owner's own default backoff for a rate limit
#: (``auth_store.DEFAULT_BLOCK_MS``, restated so this module stays light): a remote
#: report is second-hand evidence, so it buys the shortest block the owner would
#: have written on its own evidence, and the owner's own usage probe decides anything
#: longer. Pinned against the store's constant by a test.
REMOTE_QUOTA_BLOCK_MAX_MS = 60_000

#: At most one block per holder per credential per this window. With the cap above
#: this bounds what a hostile or broken holder can do to one model family on the
#: owner to 60 s in every 300 s, rather than "blocked for as long as it keeps
#: reporting".
REPORT_BLOCK_MIN_INTERVAL_S = 300.0

#: The number of worker threads the broker's loop uses for blocking sections.
#: Shared by MCP lock acquisition, provider fences and App/listing work. The GitHub
#: source has a separate bounded lane so it cannot wait behind those tasks.
LOOP_EXECUTOR_THREADS = 2

#: Bounded join for :meth:`_BrokerLoop.close` (the #2913 shape). A broker loop
#: serves only submitted coroutines, so a healthy stop is immediate; the bound is a
#: promptness claim for a wedged loop, not a wait a healthy relay ever pays.
BROKER_LOOP_STOP_TIMEOUT_S = 5.0


def _independent_result(value: Any) -> Any:
    """Give each coalesced caller its own mutable result.

    The coalescer shares one owner resolve across identical concurrent requests,
    not the mutable Grant object they later annotate. ``grant()`` stamps
    per-request ``latency_ms`` after the await; returning the shared instance
    would let one request overwrite another's timing (or expose the leader's
    stamp to a joiner). Only Grants are copied: refusal and exception objects keep
    their existing identity and propagation semantics.
    """
    return copy.deepcopy(value) if isinstance(value, Grant) else value


class _BrokerLoopClosed(RuntimeError):
    """A request reached a broker loop its relay had already closed (teardown).

    A named type, not a bare ``RuntimeError``: the borrow path maps it to the
    broker's own ``unavailable`` refusal (review round 1, R1-2), because a peer
    must not read a handler answered ``internal`` at the moment the operator shut
    the relay down as a broker bug.
    """


class _BrokerLoop:
    """ONE long-lived event loop and its thread, for every brokered request.

    See this module's docstring for why this is a correctness requirement rather
    than an optimisation. The loop is created on first use (a relay that never
    brokers anything pays nothing) and is a DAEMON thread, so a process that exits
    never waits on it.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        #: Terminal once ``close`` runs: a stopped relay's broker must not start a
        #: fresh loop behind the stop hook that was meant to quiet it.
        self._closed = False
        #: The #2913 warning latch: the thread object already reported, so repeated
        #: closes still join/re-check but name the survivor only once.
        self._survivor: threading.Thread | None = None
        self._executor: NamedExecutor | None = None

    def loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            # A CLOSED LOOP IS TERMINAL, and the check is what stops a late request
            # resurrecting one after the relay's stop hooks ran: the broker is still
            # reachable on the server while links finish tearing down, and a fresh
            # ``_BrokerLoop`` generation there would outlive the relay by definition.
            if self._closed:
                raise _BrokerLoopClosed("the credential broker's event loop is closed")
            if self._loop is not None and self._thread is not None and self._thread.is_alive():
                return self._loop
            ready = threading.Event()

            def run() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                # The store's refresh path is `await`-only, but the MCP half takes a
                # FILE lock, and a file lock acquire inside the loop thread would
                # stall every other broker request behind it. The executor is how
                # that blocking section leaves the loop without a second loop.
                self._executor = NamedExecutor(
                    max_workers=LOOP_EXECUTOR_THREADS, thread_name_prefix="mesh-broker-io"
                )
                loop.set_default_executor(self._executor)
                self._loop = loop
                ready.set()
                try:
                    loop.run_forever()
                finally:
                    # CLOSED ON THIS THREAD, for ``RelayServer._page_loop_main``'s
                    # reason: ``loop.stop`` only ends ``run_forever``, and the
                    # selector, self-pipe and default executor stay open until
                    # ``close()`` — which also shuts that executor down. Issuing the
                    # close from the stopping thread would race a coroutine still
                    # being submitted to the loop; after ``run_forever`` returns
                    # this thread is the one place the loop is provably idle.
                    #
                    # PENDING TASKS ARE CANCELLED FIRST (the page loop's M-2/M-R-1
                    # teardown): a task still awaiting ``run_in_executor`` would
                    # otherwise be destroyed pending, and its
                    # ``run_coroutine_threadsafe`` completion would never be
                    # delivered. The extra drain is unconditional because a task
                    # that completed before the stop still has its completion
                    # callback queued, and ``close`` clears the ready queue.
                    try:
                        pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
                        for task in pending:
                            task.cancel()
                        if pending:
                            loop.run_until_complete(
                                asyncio.gather(*pending, return_exceptions=True)
                            )
                        loop.run_until_complete(asyncio.sleep(0))
                    finally:
                        loop.close()

            self._thread = threading.Thread(
                target=run, name=f"mesh-broker-loop-{self.name}", daemon=True
            )
            self._thread.start()
            ready.wait(10.0)
            if self._loop is None:  # pragma: no cover - a thread that never started
                raise RuntimeError("the credential broker's event loop did not start")
            return self._loop

    def diagnostics(self) -> dict[str, Any]:
        executor = self._executor
        return executor.diagnostics() if executor is not None else {}

    def submit(self, coro: Any, *, timeout: float) -> Any:
        """Run ``coro`` on the loop and block the CALLER's thread for its result.

        Blocking here is deliberate and bounded: the caller is a relay slow-op
        worker (never a link reader — ``install`` registers ``net_broker`` as SLOW),
        so waiting occupies one bounded slot rather than the link.
        """
        future = asyncio.run_coroutine_threadsafe(coro, self.loop())
        try:
            return future.result(timeout)
        except FutureTimeoutError as exc:
            # Snapshot BEFORE cancellation removes a queued callable. Otherwise
            # the diagnostic reports an empty queue for the wait that just died.
            setattr(exc, "broker_tasks", self.diagnostics())
            future.cancel()
            raise

    def close(self, *, timeout: float = BROKER_LOOP_STOP_TIMEOUT_S) -> None:
        """Stop the loop and JOIN it, bounded, keeping a survivor findable (#2913).

        ``Thread.join(timeout)`` returns ``None`` whether or not the thread stopped,
        so the old body — schedule ``loop.stop`` and return — could not tell a
        wedged loop from a clean stop, and the caller saw success either way. Read
        the outcome from ``is_alive()`` after the join; a clean stop clears the
        handle and is silent, a survivor is REPORTED ONCE with its thread name and
        the timeout and keeps its handle.

        IDEMPOTENT, INCLUDING THE WARNING. A second ``close`` still joins and
        re-checks — that re-check is the only path that clears the handle once the
        survivor dies — but the latch (the ``_survivor`` thread object) makes it
        warn only once per episode. A thread that ignores its stop cannot be killed
        from here; this makes the condition visible, not impossible.

        THE BOUND IS PER JOIN, NOT A STOP CEILING. Five seconds is what this join
        waits once it holds ``_lock``; acquiring that lock can itself wait out the
        loop thread's ``ready.wait(10.0)`` startup gate. A relay stop composes the
        broker's join, the sync engine's identical one, and the definitions /
        rollout hooks (5 s each): roughly 40 s worst case for one relay, not five.
        """
        with self._lock:
            self._closed = True
            loop = self._loop
            thread = self._thread
            self._loop = None
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                # Closed between the check and the call. The join below is still the
                # right next step: the thread either exited (clean) or is wedged
                # somewhere outside the loop (survivor).
                pass
        if thread is None:
            return
        if thread is threading.current_thread():
            # A close issued FROM the loop thread (a coroutine doing its own
            # teardown) cannot join itself. The stop is already queued, the thread's
            # own ``finally`` closes the loop, and the handle stays set so a later
            # close from another thread can reap and clear it.
            return
        thread.join(timeout=timeout)
        with self._lock:
            if not thread.is_alive():
                if self._thread is thread:
                    self._thread = None
                if self._survivor is thread:
                    self._survivor = None
                return
            # The handle is the only thing that can observe or retry this thread
            # later, so it is KEPT while the thread is alive. An identity check
            # keeps a replacement registered meanwhile (a new generation) untouched.
            self._thread = thread
            if self._survivor is thread:
                return
            self._survivor = thread
        logger.warning(
            "mesh credentials: broker loop %s did not stop within the %.1fs timeout "
            "and is still running; nothing can kill it, so its handle is kept for a "
            "later stop",
            thread.name,
            timeout,
        )

    def is_stopped(self) -> bool:
        """Whether the loop has been closed and has no live worker thread."""
        with self._lock:
            return self._closed and (self._thread is None or not self._thread.is_alive())


@dataclass(frozen=True)
class _SignedStatement:
    """A delegation statement and the fields the signature covers."""

    grant: Any
    statement: str


def _stamp(value: Any) -> str:
    """A human-readable delegation deadline, tolerant of a damaged record."""
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(value or 0)))
    except (TypeError, ValueError, OSError):
        return "an unknown time"


def _mark_recalled(data: dict[str, Any]) -> bool:
    """Fold a live delegation record to ``recalled`` — the owner's promise not to POST.

    A pure payload mutation so it goes through the store's one read-modify-write
    primitive: ``recalled`` is a state the POST gate reads (``_delegated`` returns
    ``None`` only for a record that is NOT ``active``) and therefore a state that
    must be written by the same code path the gate reads.
    """
    record = data.get("refresh_delegate")
    if not isinstance(record, dict):
        return False
    record["state"] = "recalled"
    return True


class MeshCredentialBroker:
    """Serves ``net_broker`` on the owning device."""

    def __init__(
        self,
        *,
        root: Path | None = None,
        self_device: str = "",
        self_device_name: str = "",
        network_id: str = "",
        audit: Any = None,
        auth_store: Any = None,
        client: MeshCredentialClient | None = None,
        identity: Any = None,
        github_minter: Any = None,
        server: Any = None,
    ) -> None:
        # NO ``placement`` ATTRIBUTE, on purpose (F2): a document held here is a copy
        # that a revoke in the CLI process never reaches. See :meth:`_document`.
        self.root = root
        self.self_device = self_device
        self.self_device_name = self_device_name
        self.network_id = network_id
        self.audit = audit
        self.identity = identity
        #: The relay this broker serves, for the sync engine's member half (S3).
        #: ``None`` when a test constructs the broker directly; only an
        #: ``announce`` reaching this broker needs it, and that path is the
        #: relay's (``relay_handler``) in every production construction.
        self._server = server
        self._auth_store = auth_store
        self._owns_auth_store = False
        self._auth_store_closed = False
        self._auth_store_lock = threading.Lock()
        self._client = client
        #: The github adapter's minter seam (a test injects a fake transport here)
        #: and its one lender, built on the first mint — a relay that never lends
        #: github pays nothing (see :meth:`_lender`).
        self._github_minter = github_minter
        #: The seam a test signs a delegation statement through, so no fixture ever
        #: needs the machine's operator key (and no test can accidentally prompt).
        #: Production leaves it ``None`` and :meth:`_statement_signature` uses the
        #: operator key.
        self._refresh_signer: Any = None
        self._github_lender: github_app.GithubLender | None = None
        from local_operator.network.credentials.github_source import GithubSource

        self._github_source = GithubSource()
        #: ``(key, holder) -> hold_until_ms`` of the LATEST-ending GitHub grant this
        #: relay lent, both arms. Kept so a ``credential revoke`` receipt can state
        #: what was actually lent (review #3947 R2-m2): lowering
        #: ``github_token_hold_s`` only affects later grants, so the current setting
        #: would understate the residual on a node that cannot hear the revoke. In
        #: memory only (no token, one int per holder); a restarted relay knows
        #: nothing and the receipt then states the 24 h ceiling instead.
        self._lent_github_holds: dict[tuple[str, str], int] = {}
        self._lent_github_lock = threading.Lock()
        self._loop = _BrokerLoop(self_device[-8:] or "owner")
        self._inflight: dict[tuple[Any, ...], asyncio.Future[Any]] = {}
        #: ``{(credential_id, login_incarnation): monotonic}`` — ONE WINDOW PER
        #: SIGN-IN (#3616 QA follow-up). Keyed on the row alone, a re-sign-in on the
        #: owner reused the previous login's window and the first report about the new
        #: material was answered ``coalesced`` with nothing probed, so the borrower fell
        #: back to the provider's bare 401 plus its own re-login hint — the wrong device.
        self._report_refreshed: dict[tuple[int, str], float] = {}
        self._report_blocked: dict[tuple[str, int], float] = {}
        #: ONE lock around each report arm's read-then-stamp (review round 4, R4-n2):
        #: two reports racing the same window both read "not stamped", both answered
        #: ``refreshed`` and both audited a refresh, while the store coalesced them
        #: into ONE token POST — an acknowledgement and a record the owner did not earn.
        self._report_lock = threading.Lock()
        self._op_deadline_s = _broker_deadline_s()

    # -- construction -------------------------------------------------------

    @classmethod
    def relay_handler(cls, server: Any) -> Any:
        """The ``net_broker`` handler a relay registers: builds the broker ON DEMAND.

        WHY NOT BUILD IT AT RELAY START, which the first version did: a relay started
        before this device's first ``credential share`` found nothing to lend, got no
        broker, and refused every borrow until it was restarted (review round 1, F2).
        So the decision "do I own anything to lend" is taken PER REQUEST, from the
        document on disk; while the answer is no, the refusal is the same by-name
        ``not_implemented`` sentence a relay with no broker always gave, so the 0-peer
        behaviour is unchanged. The broker (and its one event loop) is built the first
        time the answer is yes, and kept.
        """
        from local_operator.network.credentials import reconcile as reconcile_mod
        from local_operator.network.credentials import share_push as share_push_mod
        from local_operator.network.relay import not_implemented_peer_op

        refuse = not_implemented_peer_op("net_broker")

        def _handle(link: Any, frame: dict[str, Any]) -> dict[str, Any] | None:
            # ONE broker per relay, shared with the ``credential_revoke`` local op:
            # the revoke op must reach the same mint registry this handler mints
            # into (``broker_for_relay``).
            broker = broker_for_relay(server)
            if broker is None:
                # A forge kind is answered by name whether or not this device shares
                # anything: ``access_off`` is the borrower's next step, "not implemented"
                # would read as an old build.
                if str((frame or {}).get("kind") or "") in FORGE_KINDS:
                    return {
                        "op": "ack",
                        "req": (frame or {}).get("req"),
                        "detail": forge_dispatch.on_forge_frame(None, link, frame, server=server),
                    }
                # THE MEMBER HALF NEEDS NO BROKER (sync engine, S3): a device that
                # owns nothing can still be a HOLDER, and an ``announce`` is
                # addressed to exactly that device — behind the by-name refusal
                # below it could never receive one, and the whole cadence would
                # be inert for every borrower-only peer. Only ``announce`` is
                # routed here; every other kind keeps the pre-existing refusal.
                if str((frame or {}).get("kind") or "") == "announce":
                    from local_operator.network.credentials import sync as sync_mod

                    return sync_mod.member_announce(server, link, frame)
                # THE LIFECYCLE HALF IS THE SAME CASE: ``lifecycle_announce`` is
                # addressed to a RECIPIENT, and a recipient that holds no credential
                # (the borrower-only device) is exactly who receives one. Behind the
                # refusal it could never apply a withdrawal. Authorisation is
                # unchanged: ``authorizer`` already gated this ``net_broker`` frame on
                # the SENDER's ``broker_credential`` capability in THIS device's member
                # row for it (types.OP_CAPABILITY), whatever its kind.
                if str((frame or {}).get("kind") or "") in ("renewal_claim", "renewal_push"):
                    # The renewing node's half (B1): addressed to a HOLDER, which may
                    # own nothing. Authorised like every net_broker frame (the
                    # sender's ``broker_credential`` capability), and each handler
                    # checks the sender is this key's owner on the authenticated link.
                    from local_operator.network.credentials import (
                        renewal as renewal_mod,
                    )

                    node_handler = (
                        renewal_mod.node_on_claim
                        if frame.get("kind") == "renewal_claim"
                        else renewal_mod.node_on_push
                    )
                    return {
                        "op": "ack",
                        "req": (frame or {}).get("req"),
                        "detail": node_handler(server, link, frame),
                    }
                if str((frame or {}).get("kind") or "") == "lifecycle_announce":
                    from local_operator.network.credentials.lifecycle import (
                        member_lifecycle_announce,
                    )

                    return member_lifecycle_announce(server, link, frame)
                # THE CONSENT RECONCILER'S PUSH is addressed to a RECIPIENT too, and the
                # recipient that needs it most owns nothing (no broker yet). Only a frame
                # carrying the reconciler's origin marker is routed; a bare pull
                # (``want: pull``) or any other placement frame keeps the by-name refusal.
                if (
                    str((frame or {}).get("kind") or "") == "placement"
                    and (frame or {}).get("origin") == reconcile_mod.PUSH_ORIGIN
                ):
                    return {
                        "op": "ack",
                        "req": (frame or {}).get("req"),
                        "detail": reconcile_mod.member_placement_push(server, link, frame),
                    }
                # THE SHARE PUSH, same reason: ``credential share`` pushes the new row
                # to its holder, and a borrower-only holder has no broker. Routed only
                # by its own origin marker; its receiver admits only rows naming this
                # device as a holder (``share_push.member_share_push``).
                if (
                    str((frame or {}).get("kind") or "") == "placement"
                    and (frame or {}).get("origin") == share_push_mod.SHARE_PUSH_ORIGIN
                ):
                    return {
                        "op": "ack",
                        "req": (frame or {}).get("req"),
                        "detail": share_push_mod.member_share_push(server, link, frame),
                    }
                # THE RENEW NUDGE, same reason: it is addressed to a HOLDER, and the
                # holder that most needs it (a borrower-only node) owns nothing. Its
                # receiver re-asks only the authenticated sender, only for rows that
                # name the sender owner and this device holder (``renew_push``).
                if str((frame or {}).get("kind") or "") == "renew":
                    from local_operator.network.credentials import (
                        renew_push as renew_push_mod,
                    )

                    return {
                        "op": "ack",
                        "req": (frame or {}).get("req"),
                        "detail": renew_push_mod.member_renew(server, link, frame),
                    }
                return refuse(link, frame)
            return broker.on_broker(link, frame)

        return _handle

    @classmethod
    def for_relay(cls, server: Any) -> MeshCredentialBroker | None:
        """The broker a relay serves, or ``None`` when it owns nothing to lend.

        ``None`` is the whole of the 0-peer guarantee on the owning side as well:
        a device that owns no credential has nothing to lend, so it registers no
        handler — and its ``net_broker`` then answers with the same by-name refusal
        it did before this slice existed.
        """
        root = getattr(server, "root", None)
        identity = getattr(server, "identity", None)
        self_device = str(getattr(identity, "device_id", ""))
        placement = PlacementDocument.resolve(root, self_device=self_device)
        if placement is None:
            return None
        owned = placement.keys_owned_by(self_device)
        if not owned:
            return None
        return cls(
            root=root,
            self_device=self_device,
            self_device_name=str(getattr(identity, "name", "")),
            network_id=placement.network_id,
            audit=getattr(server, "audit", None),
            identity=identity,
            client=MeshCredentialClient.for_relay(server),
            # THE RELAY THIS BROKER SERVES (S3): the sync engine's member half
            # needs the dial seam and the loop, and a second object holding them
            # would hold a second set of in-flight guards.
            server=server,
        )

    # -- the relay's peer handler ------------------------------------------

    def on_broker(self, link: Any, frame: dict[str, Any]) -> dict[str, Any]:
        """One ``net_broker`` request. Runs on a slow-op worker, never a reader.

        REGISTERED AS SLOW so the link keeps reading while a provider refresh runs
        (P0's off-reader dispatch, build plan §0 finding 4). This handler issues NO
        request over the link it is serving — it answers — so the own-link refusal
        P0 added is unreachable from here by construction.
        """
        req = frame.get("req")
        if req is None:
            # A FRAME WITH NO ``req`` CAN NEVER BE ANSWERED, so it is refused BEFORE
            # any work (QA round 1, Q2). The sender's ``PeerLink.request`` registers no
            # waiter for such a frame, and the reply is dropped as a stray on arrival.
            # Serving it anyway is what made every failed borrow on the first build
            # cost the owner a real token POST — refreshed, audited as a grant, and
            # thrown away. Refused by name through the transport's own refusal, never
            # an ack: there is nobody to read either, and an ack would look served.
            from local_operator.network.types import MeshRefusal

            raise MeshRefusal(
                "protocol_error",
                "a net_broker request must carry a req so its answer can be matched; "
                "nothing was refreshed or lent",
            )
        kind = str(frame.get("kind") or "")
        from local_operator.network.credentials import reconcile as reconcile_mod
        from local_operator.network.credentials import share_push as share_push_mod
        from local_operator.network.credentials.lifecycle import negotiated

        if kind.startswith("lifecycle_") and not negotiated(link):
            detail = _lifecycle_unsupported(kind)
        elif kind in FORGE_KINDS:
            detail = forge_dispatch.on_forge_frame(self, link, frame)
        elif kind in ("announce", "copy", "ack"):
            # THE SYNC KINDS (S3). One import for the three branches; the module
            # is stdlib-only at import, the package's stated rule.
            from local_operator.network.credentials import sync as sync_mod

            if kind == "announce":
                detail = sync_mod.member_announce(self._server, link, frame)
            elif kind == "copy":
                detail = sync_mod.owner_copy(self, link, frame)
            else:
                detail = sync_mod.owner_ack(self, link, frame)
        elif kind == "catalogue":
            from local_operator.network.credentials.catalogue import owner_catalogue

            detail = owner_catalogue(self, link, frame)
        elif kind == "grant":
            detail = self.grant(link, frame)
        elif kind == "report":
            detail = self.report(link, frame)
        elif kind == "placement" and frame.get("origin") == reconcile_mod.PUSH_ORIGIN:
            detail = reconcile_mod.member_placement_push(self._server, link, frame)
        elif kind == "placement" and frame.get("origin") == share_push_mod.SHARE_PUSH_ORIGIN:
            # Never the legacy ``placement_frame`` merge: that path would accept the
            # frame without the holder narrowing the share push's receiver applies.
            detail = share_push_mod.member_share_push(self._server, link, frame)
        elif kind == "placement":
            detail = self.placement_frame(link, frame)
        elif kind == "renew":
            # Owner -> holder: "ask me again now" (``renew_push``). A device that
            # both lends and borrows is a holder here too; a borrower-only one
            # reaches the same receiver through ``relay_handler``'s pre-broker arm.
            from local_operator.network.credentials import renew_push as renew_push_mod

            detail = renew_push_mod.member_renew(self._server, link, frame)
        elif kind == "lifecycle_read":
            detail = self.lifecycle_read(link, frame)
        elif kind == "lifecycle_ack":
            detail = self.lifecycle_ack(link, frame)
        elif kind == "lifecycle_announce":
            # Owner -> recipient: this device is the RECIPIENT of the metadata. A
            # device that owns nothing reaches the same function through
            # ``relay_handler``'s pre-broker branch.
            from local_operator.network.credentials import lifecycle as lifecycle_mod

            detail = lifecycle_mod.member_lifecycle_announce(self._server, link, frame)
        elif str(kind).startswith("lifecycle_"):
            # An unknown lifecycle kind is a peer newer than this build, not a fault
            # here: by name, and never through the ``internal`` else-branch below.
            detail = _lifecycle_unsupported(kind)
        elif kind in ("refresh_take", "refresh_return") and frame.get("authority") == "device":
            # THE AUTOMATIC LEND (design mesh-credential-renewal §B, B1): only the
            # device-authority frames are dispatched. Slice 1's signed frames stay
            # unrouted exactly as before — nothing in production mints one.
            detail = self._renewal_frame(link, frame, kind)
        elif kind in ("renewal_claim", "renewal_push"):
            # Owner -> renewing node. A node that owns nothing reaches the same
            # functions through ``relay_handler``'s pre-broker branch.
            from local_operator.network.credentials import renewal as renewal_mod

            handler = (
                renewal_mod.node_on_claim if kind == "renewal_claim" else renewal_mod.node_on_push
            )
            detail = handler(self._server, link, frame)
        else:
            detail = BrokerError(
                code="internal",
                message=f"the broker does not know the kind {kind!r}",
            ).to_detail()
        return {"op": "ack", "req": req, "detail": detail}

    # -- grant --------------------------------------------------------------

    def grant(self, link: Any, frame: dict[str, Any]) -> dict[str, Any]:
        """Authorise, coalesce, resolve, audit, reply — in that order (§3.6c)."""
        key = str(frame.get("key") or "")
        # A LABEL until the entry is read: the credential served is the one the
        # owner's own placement entry names (step 1), never this field.
        provider = str(frame.get("provider") or key)
        for_session = str(frame.get("for_session") or "")
        model_id = str(frame.get("model_id") or "")
        force = bool(frame.get("force_refresh"))
        started = time.monotonic()
        by, refused = self._caller(link, frame, key, provider)
        if refused is not None:
            return refused

        # 0. A device-bound provider is refused BY NAME before anything else: the
        #    answer does not depend on placement, and refusing it late would mean a
        #    document written before this rule could still broker it. (Checked again
        #    against the entry's own provider below, which is the one served.)
        if is_device_bound_provider(provider) or is_device_bound_provider(key):
            return self._refuse(
                link,
                key,
                provider,
                by,
                "device_bound",
                device_bound_refusal(provider),
                for_session=for_session,
            )

        # 1. The half of authorisation the transport does not know about. The
        #    network half — membership, epoch, locality and the `broker_credential`
        #    capability — was already decided at the chokepoint (types.OP_CAPABILITY
        #    maps net_broker to broker_credential, and P0's dispatcher is the only
        #    caller). Re-implementing it here would be a second authoriser.
        entry = self._entry(key)
        if entry is None or entry.owner_device != self.self_device:
            return self._refuse(
                link,
                key,
                provider,
                by,
                "not_owner",
                f"{self.self_device_name or self.self_device} does not hold {provider!r}; "
                "ask the device that signed in to it",
                for_session=for_session,
            )
        # The OWNER'S word for which login this key is. Resolving the frame's
        # ``provider`` instead let a holder of one key name another of the owner's
        # logins and be served it (found auditing F1's class).
        provider = entry.provider or provider
        if is_forge_key(key):
            # A switch, not a login: there is no bearer behind it to lend.
            return self._refuse(
                link,
                key,
                provider,
                by,
                "unsupported",
                f"{key!r} runs operations on this device and never lends a credential",
                for_session=for_session,
            )
        if is_device_bound_provider(provider):
            return self._refuse(
                link,
                key,
                provider,
                by,
                "device_bound",
                device_bound_refusal(provider),
                for_session=for_session,
            )
        # Durable owner reductions are authority even when a crash leaves the
        # peer-merged holder projection stale. Provider-wide refusal precedes
        # native resolution; caller-supplied account metadata is never consulted.
        from local_operator.network.credentials import consent
        from local_operator.network.credentials import reconcile as reconcile_mod
        from local_operator.network.types import MeshRefusal

        try:
            consent.check_borrow(self.network_id, self.self_device, by, key, root=self.root)
        except MeshRefusal as exc:
            return self._refuse(
                link, key, provider, by, exc.code, str(exc), for_session=for_session
            )
        from local_operator.network.credentials.sync import MARK_LOCAL_ONLY, SyncState

        if SyncState.load(self.network_id, self.root).mark_for(key) == MARK_LOCAL_ONLY:
            return self._refuse(
                link,
                key,
                provider,
                by,
                "local_only",
                "local-only access is not borrowed",
                for_session=for_session,
            )
        if not entry.is_holder(by):
            return self._refuse(
                link,
                key,
                provider,
                by,
                "not_a_holder",
                f"{self.self_device_name or self.self_device} does not share {provider!r} "
                f"with {by!r}",
                for_session=for_session,
            )

        # 2. Forced refreshes are refused for anyone but an admin of THIS network.
        #    They are the cheap way to provoke an IdP's refresh-token reuse
        #    detection, which revokes the whole family — the exact loss the design
        #    exists to prevent (cut line unsafe item 3).
        holder = entry.holder(by)
        if force and not self._is_admin(by):
            return self._refuse(
                link,
                key,
                provider,
                by,
                "not_authorised",
                "a forced credential refresh may only be asked for by an admin device",
                for_session=for_session,
            )

        # 2b. GITHUB IS DEVICE-SCOPED BY CONSTRUCTION (design F3). A row that says
        #     ``session`` for this key enforces nothing (the borrower has no
        #     rail-authenticated session identity) and would read as a bound that
        #     does not exist — so it is refused BY NAME before any mint work,
        #     whatever wrote it. The share verb refuses to write such a row at all.
        if github_app.is_github_key(key) and (holder is None or holder.scope != "device"):
            return self._refuse(
                link,
                key,
                provider,
                by,
                github_app.CODE_DEVICE_SCOPE,
                "this device lends GitHub to the DEVICE, not to a session; nothing was lent",
                for_session=for_session,
            )

        # 2c. A holder DERIVED from a signed approval (``reconcile``) is account-scoped,
        #     while a holder row is per key. Decide which native rows the approval
        #     covers BEFORE any refresh, from metadata alone, so an account the
        #     approval does not cover is never refreshed (zero IdP POSTs) and never
        #     served. An explicit share (``granted_by`` = the owner) skips this
        #     entirely and behaves exactly as before.
        excluded_ids: tuple[int, ...] = ()
        if reconcile_mod.is_derived(holder):
            allowed_ids, excluded_ids, scope_code = reconcile_mod.serve_gate(
                self.network_id, self.self_device, by, key, self.root
            )
            if not allowed_ids:
                return self._refuse(
                    link,
                    key,
                    provider,
                    by,
                    scope_code or reconcile_mod.CODE_UNKNOWN,
                    "the approval for this device does not cover a login that is signed in "
                    f"on {self.self_device_name or self.self_device}; nothing was lent",
                    for_session=for_session,
                )

        #     The same exclusion for an ACCOUNT-SCOPED DENIAL, on every holder kind
        #     (#3427 QA round 2, Q-4). The deny names one account; the row choice
        #     below is session-hashed, so without this about half of a borrower's
        #     sessions landed on the denied row and were refused at mint although a
        #     permitted row existed. Hiding its row here means it is neither picked
        #     nor refreshed for this peer. It is NOT added to ``peer_excluded``: this
        #     is the owner's own policy, not the holder's evidence, so "every row
        #     hidden" still answers as the owner's ``no_local_credential`` path and a
        #     denied-only pool stays refused by the mint guard. That guard (step 4,
        #     ``serving_guard`` -> ``check_borrow``) is unchanged and remains the
        #     backstop: an exclusion that misses a row still cannot lend its token.
        denied_rows, oauth_rows = self._account_denied_rows(by, key, provider)
        if denied_rows:
            excluded_ids = tuple(sorted(set(excluded_ids) | denied_rows))

        # 2d. THE BORROWER'S RESTING ROWS (``PlacementState.cool_down``): rows the
        #     requester saw answer a usage limit, hidden from THIS resolve exactly as
        #     the derived-holder exclusion above hides rows — nothing on the owner is
        #     blocked, demoted or repointed (§2.1, F3), so a peer's word still cannot
        #     take a login out of the owner's own rotation. It only narrows what this
        #     one peer is offered, which is the same thing a local row's block does
        #     for a local session. Peer ids are validated like every peer number;
        #     an id the owner does not have hides nothing.
        peer_excluded = peer_credential_ids(frame.get("exclude_credential_ids"))
        if peer_excluded:
            # Q5 (#3066): a departed row must not turn an otherwise permitted env
            # share into a missing login. Normalize only this request's cooldown
            # inputs against CURRENT owner inventory; never rewrite the holder's
            # durable rests or relax derived/account-denied/affinity restrictions.
            # Unlike _row_stamps, failure must be distinguishable from EMPTY:
            # unknown inventory keeps every exclusion and the restricted cascade.
            try:
                current_ids = self._auth_store_instance().current_credential_ids(provider)
            except Exception:  # noqa: BLE001 — unknown inventory must narrow, never broaden
                pass
            else:
                if current_ids is not None:
                    peer_excluded = tuple(row for row in peer_excluded if row in current_ids)
            excluded_ids = tuple(sorted(set(excluded_ids) | set(peer_excluded)))

        # 2e. THE BORROWER'S SELECTION INPUTS, so a remote session is load-balanced
        #     the way a local one is (``lend_selection_context``): its warm-account
        #     anchor (from ITS success receipt) and the rows its own requests just
        #     saw fail server-side (5xx/529). Both only reorder THIS resolve, among
        #     rows the peer may already be lent — nothing on the owner is pinned,
        #     demoted or blocked on a peer's word (§2.1, F3). Absent from an older
        #     borrower, which keeps today's lend exactly.
        anchor = peer_affinity(frame.get("affinity"))
        peer_demoted = peer_credential_ids(frame.get("demote_credential_ids"))
        # The OWNER's ``retry.accountSelectionPolicy`` — the setting its own local
        # sessions obey over the same pool. Read per lend, so a settings change
        # reaches remote sessions as it reaches local ones, without a relay restart.
        policy = self._selection_policy()

        # 3-5. Coalesce, resolve, audit. All on the owner's ONE loop.
        try:
            outcome = self._loop.submit(
                self._coalesced_resolve(
                    key=key,
                    provider=provider,
                    for_session=for_session,
                    model_id=model_id,
                    force=force,
                    holder_scope=holder.scope if holder is not None else "session",
                    by=by,
                    excluded_ids=excluded_ids,
                    peer_excluded=peer_excluded,
                    denied_excluded=tuple(sorted(denied_rows)),
                    denied_covers_pool=bool(denied_rows) and oauth_rows <= denied_rows,
                    anchor=anchor,
                    peer_demoted=peer_demoted,
                    policy=policy,
                ),
                timeout=max(1.0, self._op_deadline_s - HANDLER_WAIT_MARGIN_S),
            )
        except (FutureTimeoutError, TimeoutError) as exc:
            denied = self._github_timeout_denial(key, by)
            if denied is not None:
                return self._refuse(
                    link,
                    key,
                    provider,
                    by,
                    denied.code,
                    denied.message,
                    for_session=for_session,
                )
            # A resolution budget is not a request-count limiter. Diagnose only
            # callable names: never log arguments or credential-bearing reprs.
            logger.warning(
                "credential owner budget expired: %s",
                getattr(exc, "broker_tasks", self._loop.diagnostics()),
            )
            return self._refuse(
                link,
                key,
                provider,
                by,
                "owner_busy" if github_app.is_github_key(key) else "rate_limited",
                "this device could not finish checking the login in time; retry shortly",
                retry_after_ms=30_000,
                for_session=for_session,
            )
        except MeshRefusal as exc:
            return self._refuse(
                link, key, provider, by, exc.code, str(exc), for_session=for_session
            )
        except _BrokerLoopClosed:
            # THE RELAY SHUT DOWN BETWEEN THE DISPATCH AND THE SUBMIT. This is not
            # a broker bug: answer with the same by-name ``unavailable`` the other
            # late paths give, and never start a loop behind the stop hook.
            return self._refuse(
                link,
                key,
                provider,
                by,
                "unavailable",
                "this relay is shutting down, so no credential was refreshed or lent",
                for_session=for_session,
            )
        except Exception as exc:  # noqa: BLE001 — a broker bug must answer, not close the link
            return self._refuse(
                link, key, provider, by, "internal", exc.__class__.__name__, for_session=for_session
            )
        if isinstance(outcome, BrokerError):
            return self._refuse(
                link,
                key,
                provider,
                by,
                outcome.code,
                outcome.message,
                retry_after_ms=outcome.retry_after_ms,
                # The arm marker must survive the re-shaping into the wire reply, or
                # the borrower falls back to the 0-remainder rule (#3108 m1).
                reason=outcome.reason,
                for_session=for_session,
            )
        grant: Grant = outcome
        # Recheck the actual requester after the asynchronous/coalesced result;
        # a grant observed before withdrawal cannot authorize a later response.
        try:
            consent.check_borrow(
                self.network_id, self.self_device, by, key, grant.identity, self.root
            )
        except MeshRefusal as exc:
            return self._refuse(
                link, key, provider, by, exc.code, str(exc), for_session=for_session
            )
        grant.latency_ms = int((time.monotonic() - started) * 1000)
        ref = grant.credential_ref
        # This is an observation of the already-consented outcome, never another
        # selector call. Display labels (possibly email) intentionally stay on
        # this owner's audit; unknown/non-ranking mint paths remain unranked.
        from local_operator.providers.auth_store import credential_identity

        selection = grant.selection if isinstance(grant.selection, SelectionExplanation) else None
        label = selection.label if selection is not None else credential_identity(grant.identity)
        detail: dict[str, Any] = {
            "credential_key": key,
            "act": self.self_device,
            "sub": by,
            "grant_id": grant.grant_id,
            "credential_kind": ref.kind,
            "scope": grant.scope.kind,
            "refreshed": grant.refreshed,
            "latency_ms": grant.latency_ms,
            # The owner row lent (an id, never an email) and whether the borrower's
            # anchor chose it. ``anchored`` is read off the RESULT: the selector
            # puts an honoured anchor first, so the lent row equal to the anchor is
            # exactly "the anchor was eligible and won".
            "credential_id": int(ref.credential_id),
            "anchored": anchor is not None
            and (ref.credential_id, ref.account_created_at) == anchor,
            "policy": policy,
            "account_label": label if isinstance(label, str) else None,
            "ranked_reason": selection.audit_reason() if selection is not None else "unranked",
        }
        self._audit(
            "credential.grant",
            actor=self.self_device,
            subject=by,
            session_id=for_session,
            detail=detail,
        )
        # G9: ids only, so a later ``member rm`` can name what this holder may still
        # serve from its hold if it is unreachable when it is removed (``lends.py``).
        # (Distinct local names: binding ``github_app`` here would make it a local
        # for the WHOLE function and break its earlier module-level uses.)
        from local_operator.network.credentials.github import is_installation_grant
        from local_operator.network.credentials.lends import note_lend

        note_lend(
            self.root,
            self.network_id,
            holder=by,
            key=key,
            grant_id=grant.grant_id,
            until_ms=max(int(grant.grant_expires_at_ms or 0), int(grant.hold_until_ms or 0)),
            revocable=is_installation_grant(grant),
        )
        return grant.to_detail()

    async def _coalesced_resolve(self, **fields: Any) -> Any:
        """Share one resolve between askers that arrive together (§3.4).

        The LEADER runs it; a joiner waits ``JOIN_WINDOW_S`` for the leader's
        answer and resolves itself if that expires. Identity of the shared ask is
        ``(key, for_session, force)``: a joiner must never receive an answer to a
        different question, and two sessions asking are asking for two different
        stickiness decisions.
        """
        ckey = (
            fields["key"],
            fields["for_session"],
            bool(fields["force"]),
            fields.get("by", ""),
            fields.get("model_id", ""),
            fields.get("holder_scope", ""),
            # A derived holder's exclusion set is part of WHAT is being asked: two askers
            # with different permitted rows must never share one resolve.
            tuple(fields.get("excluded_ids", ())),
            tuple(fields.get("peer_excluded", ())),
            tuple(fields.get("denied_excluded", ())),
            bool(fields.get("denied_covers_pool", False)),
            # The anchor and the peer's demotions change which row wins, so they
            # are part of the question too.
            fields.get("anchor"),
            tuple(fields.get("peer_demoted", ())),
            fields.get("policy", ""),
        )
        loop = asyncio.get_running_loop()
        slot = self._inflight.get(ckey)
        if slot is not None:
            try:
                return _independent_result(
                    await asyncio.wait_for(asyncio.shield(slot), JOIN_WINDOW_S)
                )
            except Exception:  # noqa: BLE001 — the leader's answer is not mine to adopt
                return await self._resolve_once(**fields)
        slot = loop.create_future()
        self._inflight[ckey] = slot
        try:
            value = await self._resolve_once(**fields)
            with suppress(Exception):
                slot.set_result(value)
            return _independent_result(value)
        except BaseException as exc:
            with suppress(Exception):
                slot.set_exception(exc)
                # The leader propagates this same failure to grant(), but nobody
                # necessarily joined its publication slot. Observe that copy here
                # before removing it, or an ordinary refused grant also emits an
                # unrelated "Future exception was never retrieved" diagnostic.
                # Reading the exception does not consume it: existing joiners still
                # receive it and retain their current resolve/refusal behavior.
                slot.exception()
            raise
        finally:
            if self._inflight.get(ckey) is slot:
                del self._inflight[ckey]
        # The slot is dropped once the answer is published: a joiner that read it
        # before then still receives that answer, and one that arrives afterwards
        # becomes the next leader and resolves for itself. The dict therefore cannot
        # grow with the number of sessions a long-lived relay has ever seen.

    async def _resolve_once(
        self,
        *,
        key: str,
        provider: str,
        for_session: str,
        model_id: str,
        force: bool,
        holder_scope: str,
        by: str,
        excluded_ids: tuple[int, ...] = (),
        peer_excluded: tuple[int, ...] = (),
        denied_excluded: tuple[int, ...] = (),
        denied_covers_pool: bool = False,
        anchor: tuple[int, int] | None = None,
        peer_demoted: tuple[int, ...] = (),
        policy: str | None = None,
    ) -> Any:
        """The owner's own read-only resolve. Returns a :class:`Grant` or a refusal.

        ``peer_excluded`` is the subset of ``excluded_ids`` the REQUESTER named (its
        resting rows). It changes what may win: see the guard after the resolve.
        ``denied_excluded`` is the subset hidden because the requester is denied that
        ACCOUNT (``grant`` step 2c); it narrows the same way, and
        ``denied_covers_pool`` says every native OAuth row was one of them.
        ``anchor`` / ``peer_demoted`` are the requester's affinity anchor and 5xx
        demotions, applied through ``lend_selection_context``.
        """
        if github_app.is_github_key(key):
            return await self._resolve_github(
                key=key,
                provider=provider,
                for_session=for_session,
                holder_scope=holder_scope,
                by=by,
            )
        if is_mcp_key(key):
            return await self._resolve_mcp(
                key=key,
                provider=provider,
                for_session=for_session,
                force=force,
                holder_scope=holder_scope,
                by=by,
            )
        from local_operator.providers.account_affinity import lend_selection_context
        from local_operator.providers.account_selection_trace import capture_selection

        store = self._auth_store_instance()
        before = self._row_stamps(provider)
        try:
            # THE SAME SELECTOR A LOCAL TURN RUNS, fed the inputs a local turn has:
            # the operator's selection policy, the borrower's warm-account anchor,
            # and its 5xx demotions.
            with (
                lend_selection_context(policy, anchor, frozenset(peer_demoted)),
                capture_selection(),
            ):
                access = await store.get_oauth_access(
                    provider,
                    for_session or None,
                    force_refresh=force,
                    # READ-ONLY ON THE OWNER (§2.1). A peer's request never writes
                    # stickiness and never blocks one of the owner's rows: a lender
                    # that let a borrower re-point the owner's own account would be a
                    # delegation that is not narrower than the delegator's, which is
                    # the rule §3.3 states. A successful refresh still persists the
                    # rotated token — that is the same account's own bookkeeping, and
                    # dropping it would throw away a single-use refresh token.
                    read_only=True,
                    model_id=model_id,
                    # Rows a derived holder's approval does not cover are hidden from
                    # THIS resolve only (nothing is blocked or repointed): they are
                    # neither picked nor refreshed on a peer's behalf.
                    exclude_credential_ids=excluded_ids or None,
                    # m3 (#3066): env precedes stored API keys in the ordinary
                    # cascade. Under a real row exclusion, skip NON-row tiers
                    # before resolving, not by retrying a refused ambient winner.
                    # Keep the post-resolve id0 guard as a fail-closed backstop.
                    persisted_kinds=(frozenset({"oauth", "api_key"}) if excluded_ids else None),
                )
        except Exception as exc:  # noqa: BLE001 — classified below, never propagated
            return self._classify_refresh_failure(exc, key, by=by, for_session=for_session)
        if (
            denied_excluded
            and access is not None
            and str(getattr(access, "kind", "oauth") or "oauth") != "oauth"
        ):
            # AN ACCOUNT DENY IS ABOUT IDENTITY-BEARING LOGINS (#3437 QA Q-1, review
            # R1-2). With the denied OAuth row hidden, the cascade fell through to a
            # static API-key row that carries no account, and the mint guard refused
            # it ``scope_unknown`` ("Sign in again"), a remedy that cannot help when
            # the cause is the operator's own denial. Base never reached that tier
            # (the OAuth row won first), so under an account exclusion only an OAuth
            # row may win; anything else reads as "nothing left", answered below.
            access = None
        if (
            (peer_excluded or denied_excluded)
            and access is not None
            and int(getattr(access, "credential_id", 0) or 0) <= 0
        ):
            # A PEER'S EXCLUSION MAY ONLY NARROW, NEVER REACH A NON-ROW TIER (review
            # round 1, M1). ``exclude_credential_ids`` hides stored rows (tiers 3, 4,
            # 6); with every row hidden the cascade fell through to the env/provider
            # API key (tier 5) or the fallback resolver (tier 7), whose id is 0 — so a
            # holder that named every row was lent a key the owner's own routing would
            # never have served it (typically pay-as-you-go, not the shared login).
            # Under a peer exclusion only a stored row (id > 0) may win; anything
            # else reads as "nothing left", answered below.
            access = None
        if access is None and denied_covers_pool:
            # EVERY NATIVE OAUTH LOGIN THIS PROVIDER HAS IS AN ACCOUNT THE HOLDER IS
            # DENIED. The answer the mint guard gave before the exclusion existed,
            # in its own words, and the one a denial is: ``not_a_holder``, not
            # "nothing signed in" or "sign in again" (a re-login cannot help). Judged
            # on the OAuth rows (the inventory), not every enabled row, so a static
            # key beside them does not turn a denial into a missing login (R1-2).
            return BrokerError(
                code="not_a_holder",
                key=key,
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
                message="credential permission refused: not_a_holder",
            )
        if access is None and peer_excluded:
            # EVERY LENDABLE ROW WAS EXCLUDED BY THE HOLDER (QA round 1, Q3). Not
            # "nothing signed in": the rows exist and the holder saw them answer a
            # usage limit. Judged on the owner's own id space — only an excluded id
            # this device really has counts, so a stale list over a logged-out owner
            # still reads as the logout it is. The holder's window is the HOLDER's
            # evidence: the borrower renders it from its own cooldowns
            # (``client._resting_refusal``) rather than caching this.
            #
            # WHAT THE OWNER ADDS (#3066 follow-up, review r2 n2): the rows the holder
            # did NOT exclude may be kept out by THIS device's own blocks. Their
            # earliest PROVEN reopening rides ``retry_after_ms`` under the same marker,
            # so the borrower can state the earlier of the two waits instead of only
            # its own. Only a proven time travels (``QuotaEligibility.retry_after_ms``
            # is 0 otherwise), and 0 still means "nothing to add". The marker keeps a
            # borrower of any build reading this as the holder's exclusion
            # (``BrokerError.is_holder_exclusion`` checks ``reason`` first), so a
            # remainder here is never cached as the owner's own pool state.
            if set(peer_excluded) & set(self._row_stamps(provider)):
                owner_quota = self._quota_eligibility(provider, model_id, excluded_ids)
                return BrokerError(
                    code="quota_blocked",
                    key=key,
                    owner_device=self.self_device,
                    owner_device_name=self.self_device_name,
                    retry_after_ms=owner_quota.retry_after_ms if owner_quota is not None else 0,
                    message=(
                        f"every lendable login for {provider!r} was excluded by the holder, "
                        "which saw them rate-limited; nothing was lent"
                    ),
                    reason=QUOTA_REASON_HOLDER_EXCLUDED,
                )
        if access is None:
            # THE EMPTY ANSWER IS SPLIT BY ITS CAUSE (audit Q5 #9). ``quota_blocked``
            # had no producer: the owner's cascade excludes blocked rows
            # (``is_blocked_for_model``), so a peer asking for a family whose cap is
            # spent received ``no_local_credential`` — "nothing usable is signed in
            # here", cached for 300 s with a re-login remedy — for a rate limit that
            # heals on its own. When EVERY row this provider has is blocked for the
            # requested model, that block is the reason, and the remainder travels
            # with the code so the borrower waits the real time instead of guessing.
            #
            # AND THE USAGE GATE, NOT ONLY THE SQL BLOCK (2026-10-28 follow-up): the
            # selector also drops rows whose cached usage reads ``depleted``, so once
            # one block timer lapsed while the evidence still said spent, a fully
            # spent pool answered ``no_local_credential`` and sent the borrower to
            # re-login. The verdict now comes from the store's own eligibility read,
            # over the same rows this resolve could pick (the holder's exclusions are
            # not candidates), so the broker carries no quota policy of its own. An
            # ``unknown`` usage verdict is not a limit, so mixed or unread evidence
            # still answers ``no_local_credential``; a remainder travels only when
            # every row's reopening is proven, otherwise the code goes alone.
            quota = self._quota_eligibility(provider, model_id, excluded_ids)
            if quota is not None and quota.all_quota_limited:
                blocked_ms = quota.retry_after_ms
                return BrokerError(
                    code="quota_blocked",
                    key=key,
                    owner_device=self.self_device,
                    owner_device_name=self.self_device_name,
                    retry_after_ms=blocked_ms,
                    # The OWNER's state, not the holder's exclusion: marked so a
                    # borrower never renders its own cooldowns for it (#3108 m1).
                    reason=QUOTA_REASON_POOL_DEPLETED,
                    message=(
                        f"every login for {provider!r} is rate-limited on this device "
                        + (
                            f"for another {max(1, blocked_ms // 1000)} s"
                            if blocked_ms
                            else "until its usage window resets"
                        )
                    ),
                )
            # THE DEAD PROVIDER GRANT ENDS HERE, NOT IN ``grant_invalid`` (owner-relogin
            # design §3.5 gap 2, as the code actually runs). The cascade catches a
            # tombstoned row's ``CredentialInvalidError`` per row and moves on, so a
            # provider whose only lendable login the IdP refused reaches this arm with
            # ``access is None`` — the refusal the borrower reads stays exactly
            # ``no_local_credential``. What was missing is the OWNER's record: when a
            # row this resolve could have lent carries the IdP's verdict, only a fresh
            # sign-in here helps, and that is the repair row the doctor and the inbox
            # read. A provider with nothing signed in writes nothing.
            if self._lendable_grant_is_dead(provider, excluded_ids):
                self._record_reauth_required(key, by, for_session=for_session)
            return BrokerError(
                code="no_local_credential",
                key=key,
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
                message=f"nothing usable is signed in for {provider!r} on this device",
            )
        if not getattr(access, "access_token", None):
            return BrokerError(
                code="no_local_credential",
                key=key,
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
                message=f"nothing usable is signed in for {provider!r} on this device",
            )
        raw = access.raw if isinstance(getattr(access, "raw", None), dict) else {}
        token_exp_ms = int(raw.get("expires") or 0)
        # ``refreshed`` AN OBSERVATION, NOT AN ATTRIBUTION: the owner's row for the
        # winning credential was rewritten while THIS request was being served, which
        # means the bearer being handed back was minted during the request rather than
        # read from storage. The store stamps ``updated_at`` on every write, and a
        # successful refresh persists the rotated token, so a moved stamp is exactly
        # that fact. Read before and after on purpose — the alternative, asking the
        # store "did YOU refresh", is not a question it answers, and a caller that
        # guesses would report a refresh the owner never did.
        #
        # Under CONCURRENCY two askers that overlapped the same exchange both see the
        # moved stamp, and both are right: each is holding the freshly minted bearer.
        # That is why no caller may treat this flag as "I caused a POST".
        refreshed = self._row_stamps(provider).get(int(access.credential_id), 0) > before.get(
            int(access.credential_id), 0
        )
        return self._mint_checked(
            by=by,
            key=key,
            provider=provider,
            token=str(access.access_token),
            credential_id=int(access.credential_id),
            account_created_at=int(getattr(access, "account_created_at", 0) or 0),
            account_ref=getattr(access, "account_ref", None) or "",
            selection=getattr(access, "selection", None),
            kind=str(getattr(access, "kind", "oauth") or "oauth"),
            token_exp_ms=token_exp_ms,
            refreshed=refreshed,
            holder_scope=holder_scope,
            for_session=for_session,
            identity={
                name: str(value)
                for name, value in (
                    ("account_id", getattr(access, "account_id", None)),
                    ("email", getattr(access, "email", None)),
                    ("org_id", getattr(access, "org_id", None)),
                )
                if value
            },
        )

    async def _resolve_mcp(
        self,
        *,
        key: str,
        provider: str,
        for_session: str,
        force: bool,
        holder_scope: str,
        by: str,
    ) -> Any:
        """Serve an MCP server's ACCESS TOKEN, refreshed by the owner's own path.

        MCP is class 5 in the design's inventory: the ACCESS token may be brokered,
        the GRANT may not, because a new grant can only be created by an interactive
        loopback callback on this device. The refresh is the owner's own
        ``ensure_mcp_oauth_fresh`` — running here, on the owner — which takes the
        existing cross-process file lock (``_oauth_refresh_lock``) and short-circuits
        before any POST on a grant the server already rejected
        (``GRANT_DEAD_AT_KEY``). The borrower never builds an ``OAuthClientProvider``
        and never binds the callback port.
        """
        del force  # a forced MCP refresh is not offered in v1; the deadline bounds it
        url = mcp_url_from_key(key)
        try:
            from local_operator.mcp.auth import (
                MCP_OAUTH_PROVIDER,
                McpTokenStorage,
                ensure_mcp_oauth_fresh,
            )
            from local_operator.mcp.config import MCPHttpServerConfig
        except Exception as exc:  # noqa: BLE001 — reported as a refusal, not a crash
            return BrokerError(
                code="internal",
                key=key,
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
                message=f"the MCP store is unavailable here ({exc.__class__.__name__})",
            )
        store = self._auth_store_instance()
        storage = McpTokenStorage(url, store)
        unavailable = BrokerError(
            code="unavailable",
            key=key,
            owner_device=self.self_device,
            owner_device_name=self.self_device_name,
            message=(
                "the owner's MCP grant state could not be verified; "
                "check its credential store and retry"
            ),
        )
        # A known-rejected family must cost no refresh/discovery request, even
        # when its old access token quotes a future expiry. An unreadable marker
        # is not proof that the family is alive (grant_is_dead alone is lossy).
        marker = storage.grant_marker()
        if marker is None:
            return unavailable
        # The ROW's integer id. ``storage.credential_id`` is NOT one: it is the logical
        # string ``mcp_oauth:<url>``, and ``int()`` of it made every MCP grant answer
        # ``internal ValueError`` (review round 1, F4).
        row_id = self._mcp_row_id(url)
        if row_id is None:
            return BrokerError(
                code="no_local_credential",
                key=key,
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
                message=f"nothing is signed in to {url!r} on this device",
            )
        # Redirect custody (S-6, design §4.6.2): while Radient Cloud holds a
        # refresh_custody lease for this MCP key, serve the access token the
        # lease service's single refresher returns (/bearer) instead of the
        # stale local row.
        from local_operator.remote_compute.credential_lease_custody import (
            CustodyRegistryUnavailable,
            custody_entry_for_key,
        )

        try:
            custody_entry = custody_entry_for_key(key, self.root)
        except CustodyRegistryUnavailable:
            return BrokerError(
                code="unavailable",
                key=key,
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
                message=(
                    "the credential custody registry on this device is unreadable; "
                    "refusing to serve an MCP token"
                ),
            )
        except Exception:  # noqa: BLE001 — no custody module => local path
            custody_entry = None
        if custody_entry is not None and custody_entry.state == "active":
            from local_operator.remote_compute.credential_lease_custody import (
                resolve_custody_bearer,
            )

            try:
                custody_bearer = await resolve_custody_bearer(key, config_dir=self.root)
            except Exception as exc:  # noqa: BLE001 — class only, never the bearer
                logger.warning("mcp custody bearer failed: %s", type(exc).__name__)
                return BrokerError(
                    code="refresh_failed",
                    retry_after_ms=30_000,
                    message=(
                        "the Radient Cloud credential lease service could not resolve an "
                        "MCP access token"
                    ),
                    key=key,
                    owner_device=self.self_device,
                    owner_device_name=self.self_device_name,
                )
            from local_operator.remote_compute.credential_lease_custody import (
                parse_iso_epoch,
            )

            if github_app.is_github_mcp_url(url):
                # Same GitHub-hosted-MCP limited-token confirmation the local
                # path runs: a custody bearer is not exempt from it.
                try:
                    await asyncio.to_thread(
                        github_app.check_limited_token_remembered,
                        custody_bearer.access_token,
                        root=self.root,
                        minter=self._github_minter,
                        check=self._github_source.confirm,
                    )
                except github_app.GithubTokenError as exc:
                    return BrokerError(
                        code=github_app.token_refusal_code(exc.kind),
                        key=key,
                        owner_device=self.self_device,
                        owner_device_name=self.self_device_name,
                        retry_after_ms=30_000 if exc.kind == "unverified" else 0,
                        message=github_app.mcp_login_refusal_message(exc.kind, url),
                    )
            custody_expiry = parse_iso_epoch(custody_bearer.expires_at)
            return self._mint_checked(
                by=by,
                key=key,
                provider=provider,
                token=custody_bearer.access_token,
                credential_id=row_id,
                kind="mcp-oauth",
                token_exp_ms=int(custody_expiry * 1000) if custody_expiry else 0,
                refreshed=True,
                holder_scope=holder_scope,
                for_session=for_session,
                identity={},
            )
        # ``refreshed`` IS OBSERVED, NOT ASSUMED (audit Q5 #8). The provider path
        # watches the row's ``updated_at`` move across the resolve, and MCP rows are
        # written through the same ``upsert_credential``; this call was a hard-coded
        # ``False``, so every borrower and every audit record was told an MCP grant
        # never refreshed, whatever ``ensure_mcp_oauth_fresh`` had just done.
        #
        # The same read the provider path makes, read before the refresh runs.
        before = self._row_stamps(MCP_OAUTH_PROVIDER)
        if not marker.is_dead:
            try:
                await ensure_mcp_oauth_fresh(url, MCPHttpServerConfig(url=url), store)
            except Exception as exc:  # noqa: BLE001 — a refresh failure is a refusal
                return self._classify_refresh_failure(exc, key, by=by, for_session=for_session)

        refreshed = self._row_stamps(MCP_OAUTH_PROVIDER).get(row_id, 0) > before.get(row_id, 0)
        # Refresh may have tombstoned this family or a new login may have
        # replaced it while we awaited. Bind the access read to the CURRENT
        # existing chain, not the marker cached before that await.
        selected_marker = storage.grant_marker()
        if selected_marker is None:
            return unavailable
        try:
            tokens = await storage.get_tokens()
        except Exception as exc:  # noqa: BLE001
            return BrokerError(
                code="internal",
                key=key,
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
                message=exc.__class__.__name__,
            )
        token = str(getattr(tokens, "access_token", "") or "")
        expiry = storage.stored_token_expiry()
        current_marker = storage.grant_marker()
        if current_marker is None or current_marker.stamp != selected_marker.stamp:
            return unavailable
        if current_marker.is_dead or not token or _already_expired(expiry):
            # The row exists but holds no USABLE access token: either it has none, or
            # the token it has died and the refresh above could not replace it (no
            # reachable authorization server, a grant the server already rejected).
            # Only an interactive login can produce a live one, and that login can
            # only happen HERE. The peer is told `interactive_required`; the OWNER
            # gets no pushed notice — the mechanism is the `credential.report` row
            # written below, which `credentials/repair.py` derives into the repair
            # row that `lop network doctor` and the `/network` panel show here.
            # Never the other way round, because the borrower has no browser flow to
            # offer.
            #
            # WHY AN EXPIRED TOKEN IS A REFUSAL AND NOT A GRANT (audit round 2): the
            # owner can see the expiry it is about to lend, and serving it would hand
            # the peer a bearer its own record calls dead — a 401 at the MCP server
            # with no repair path for the operator, which is exactly the state §4.7's
            # `interactive_required` row exists to prevent. Measured on the rig with a
            # genuinely expired row (`tokens_obtained_at` two hours back, `expires_in`
            # 3600): before this, the peer received the dead bearer and read a bare 401.
            self._audit(
                "credential.report",
                actor=self.self_device,
                subject=by,
                session_id=for_session,
                detail={
                    "credential_key": key,
                    "act": self.self_device,
                    "sub": by,
                    "failure": "interactive_required",
                },
            )
            return BrokerError(
                code="interactive_required",
                key=key,
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
                message=render_repair_notice(self.self_device_name or self.self_device, key),
            )
        if github_app.is_github_mcp_url(url):
            # A GitHub-hosted MCP server's login is a GitHub credential: lent only
            # once GitHub confirms the access token is a limited (fine-grained) one.
            # The check is remembered per token value and runs off the loop because
            # it makes one bounded HTTP request; an unanswered check refuses.
            try:
                await asyncio.to_thread(
                    github_app.check_limited_token_remembered,
                    token,
                    root=self.root,
                    minter=self._github_minter,
                    check=self._github_source.confirm,
                )
            except github_app.GithubTokenError as exc:
                return BrokerError(
                    code=github_app.token_refusal_code(exc.kind),
                    key=key,
                    owner_device=self.self_device,
                    owner_device_name=self.self_device_name,
                    retry_after_ms=30_000 if exc.kind == "unverified" else 0,
                    message=github_app.mcp_login_refusal_message(exc.kind, url),
                )
        return self._mint_checked(
            by=by,
            key=key,
            provider=provider,
            token=token,
            credential_id=row_id,
            kind="mcp-oauth",
            token_exp_ms=int(expiry * 1000) if expiry else 0,
            refreshed=refreshed,
            holder_scope=holder_scope,
            for_session=for_session,
            identity={},
        )

    def _mint_checked(self, *, by: str, **fields: Any) -> Grant | BrokerError:
        """Owner-selected identity + current denial, serialized only at mint.

        Refresh runs outside this bounded lock. A revoke that lands while refresh
        awaits wins here before mint; account constraints use OAuthAccess identity,
        never a peer's account_ref. The lock order remains consent -> placement.
        """
        from local_operator.network.credentials import consent
        from local_operator.network.types import MeshRefusal

        try:
            with consent.serving_guard(
                self.network_id,
                self.self_device,
                by,
                str(fields["key"]),
                fields["identity"],
                self.root,
            ):
                from local_operator.network.credentials.sync import (
                    MARK_LOCAL_ONLY,
                    SyncState,
                )

                if (
                    SyncState.load(self.network_id, self.root).mark_for(str(fields["key"]))
                    == MARK_LOCAL_ONLY
                ):
                    raise MeshRefusal("local_only", "local-only access is not borrowed")
                entry = self._entry(str(fields["key"]))
                if (
                    entry is None
                    or entry.owner_device != self.self_device
                    or not entry.is_holder(by)
                ):
                    raise MeshRefusal("not_a_holder", "holder authority changed before mint")
                from local_operator.network.credentials import (
                    reconcile as reconcile_mod,
                )

                if reconcile_mod.is_derived(entry.holder(by)):
                    # Account-scoped derived grant: re-verify the signed scope against the
                    # row the resolve actually used, under the same lock a revoke takes.
                    reconcile_mod.derived_mint_check(
                        self.network_id,
                        self.self_device,
                        by,
                        str(fields["key"]),
                        fields["identity"],
                        self.root,
                        credential_id=int(fields["credential_id"]),
                        kind=str(fields["kind"]),
                    )
                return self._mint_grant(**fields)

        except MeshRefusal as exc:
            # A typed refusal is a normal coalesced outcome, not an unobserved
            # Future exception (and never a grant containing rejected material).
            return BrokerError(
                code=exc.code,
                message=str(exc),
                key=str(fields["key"]),
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
            )

    def _mint_grant(
        self,
        *,
        key: str,
        provider: str,
        token: str,
        credential_id: int,
        kind: str,
        token_exp_ms: int,
        refreshed: bool,
        holder_scope: str,
        for_session: str,
        identity: dict[str, str],
        account_created_at: int = 0,
        account_ref: str = "",
        selection: SelectionExplanation | None = None,
    ) -> Grant:
        """Build the grant, applying §3.3's narrowing rule to the expiry.

        ``min(token_expiry, now + grant_ttl_s)``. The borrower's copy never outlives
        the owner's token, and never outlives the configured TTL — which is what
        bounds how long a peer removed from ``holders`` still holds a live bearer
        (design §3.7: revocation latency is bounded, not zero, and the guide says so
        rather than glossing it).
        """
        now_ms = int(time.time() * 1000)
        ttl_ms = int(_grant_ttl_s(self.root) * 1000)
        ceiling = now_ms + ttl_ms
        grant_exp = min(token_exp_ms, ceiling) if token_exp_ms else ceiling
        return Grant(
            access_token=token,
            kind="bearer" if kind in ("oauth", "mcp-oauth") else "api_key",
            token_expires_at_ms=token_exp_ms,
            grant_expires_at_ms=grant_exp,
            hold_until_ms=_offline_hold_until_ms(self.root, now_ms, token_exp_ms, grant_exp),
            credential_ref=CredentialRef(
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
                provider=provider,
                kind=kind,
                credential_id=credential_id,
                account_created_at=account_created_at,
                account_ref=account_ref,
            ),
            served_by=self.self_device,
            refreshed=refreshed,
            scope=GrantScope(
                kind="device" if holder_scope == "device" else "session",
                session_id="" if holder_scope == "device" else for_session,
            ),
            identity=identity,
            selection=selection,
            grant_id=f"g_{os.urandom(8).hex()}",
        )

    # -- github: App installation tokens ------------------------------------

    def _lender(self) -> github_app.GithubLender:
        """The broker's ONE github lender (minter + revoke registry), built lazily.

        Built on the first mint so a relay that never lends github pays nothing;
        the event loop it is handed is the broker's own — the revoker schedules
        there and its DELETE calls run in the loop's executor, off the loop.
        """
        if self._github_lender is None:
            minter = self._github_minter
            if minter is None:
                minter = github_app.default_minter()
            self._github_lender = github_app.GithubLender(minter=minter)
            self._github_lender.attach_loop(self._loop.loop())
            self._github_lender.attach_audit(self._github_audit_sink)
        return self._github_lender

    def _github_audit_sink(
        self, cause: str, key: str, holder: str, revoked: int, deferred: int
    ) -> None:
        """One ``credential.revoke`` row per revoke batch, act/sub included.

        ``cause`` separates the three paths an incident reader must tell apart:
        ``grant_expired`` (the scheduled window-end revoke), ``revoked`` (the
        operator's immediate revoke), and the retry that follows a failed call.
        """
        self._audit(
            "credential.revoke",
            actor=self.self_device,
            subject=holder,
            detail={
                "credential_key": key,
                "act": self.self_device,
                "sub": holder,
                "cause": cause,
                "revoked": revoked,
                "deferred": deferred,
            },
        )

    def revoke_outstanding(self, key: str, holder: str, *, cause: str = "revoked") -> int:
        """DELETE every outstanding token for ``(key, holder)`` now (the revoke op).

        Zero without a lender: nothing was ever minted on this relay, so there is
        nothing to revoke. The lender bounds this call's own wait (``REVOKE_SYNC_MAX``)
        and schedules the rest; a DELETE that fails is retried while the relay
        lives, and the token's own hour is the hard bound underneath.

        A ``forge:`` key has no token out there: its running operations end instead.
        """
        if is_forge_key(key):
            forge_dispatch.kill_jobs(self._server, key=key, device_id=holder, cause=cause)
            return 0
        if github_app.is_github_key(key):
            self._github_source.invalidate()
        lender = self._github_lender
        if lender is None or not github_app.is_github_key(key):
            return 0
        return lender.revoke_holder(holder, key=key, cause=cause)

    def tracks_lent_token(self, key: str, holder: str) -> bool:
        """Whether :meth:`revoke_outstanding` would find a token for ``(key, holder)`` now.

        The ``member rm`` receipt asks this before counting an App lend as
        "revocation requested" (G9 review R1-1): the DELETE reaches only the
        lender's IN-MEMORY registry, so after a relay restart a ledger row can name
        a token nothing will revoke. Deliberately NOT :meth:`lent_hold_until_ms` —
        that map also records token lends, which no DELETE reaches.
        """
        lender = self._github_lender
        if lender is None or not github_app.is_github_key(key):
            return False
        return lender.outstanding(key=key, holder=holder) > 0

    def revoke_all_outstanding(self, *, cause: str = "panic") -> int:
        """DELETE every outstanding lent GitHub token, for every holder, now.

        The owner half of "a panic ends the hold" (lease review M1): a panic only
        latches trust and closes links, which a minted GitHub installation token
        outlives by up to its hour on the holder. ``GithubLender.revoke_all_holders``
        is the existing primitive for exactly this; until this method it had no
        caller. Zero without a lender: nothing was ever minted on this relay.
        Provider (OAuth) grants have no issuer-side revoke — the borrower's trust
        fence (``MeshCredentialClient._self_membership_active``) ends those.
        Running forge operations end as well; they are not counted, being no tokens.
        """
        forge_dispatch.kill_jobs(self._server, cause=cause)
        self._github_source.invalidate()
        lender = self._github_lender
        if lender is None:
            return 0
        return lender.revoke_all_holders(key=github_app.GITHUB_KEY, cause=cause)

    def _github_scope_refusal(self, key: str, by: str) -> BrokerError | None:
        """No forge source supplies a verified read-only account identity today.

        App/config labels, a PAT and a peer's account_ref cannot prove
        it. With an account-specific deny, refuse ambiguity BEFORE resolving a
        source, extracting its key/token, or queueing an upstream mint. Never
        hold the consent flock while network/subprocess work awaits; current
        denial is checked again at boundaries and before the grant is emitted.
        """
        from local_operator.network.credentials import consent
        from local_operator.network.types import MeshRefusal

        try:
            consent.check_borrow(self.network_id, self.self_device, by, key, {}, self.root)
        except MeshRefusal as exc:
            return BrokerError(
                code=exc.code,
                message=str(exc),
                key=key,
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
            )
        return None

    def _github_timeout_denial(self, key: str, by: str) -> BrokerError | None:
        """A revoke during a slow read must not become a reusable transient.

        These are the grant's existing gates, read again AFTER the await; no
        lookup result or timeout may outrank a now-known holder/consent denial.
        """
        if not github_app.is_github_key(key):
            return None
        entry = self._entry(key)
        if entry is None or entry.owner_device != self.self_device or not entry.is_holder(by):
            return BrokerError(
                code="not_a_holder",
                key=key,
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
                message="this device no longer permits this GitHub borrow",
            )
        return self._github_scope_refusal(key, by)

    async def _resolve_github(
        self,
        *,
        key: str,
        provider: str,
        for_session: str,
        holder_scope: str,
        by: str,
    ) -> Any:
        """Serve one github bearer from the owner's source ladder (§3.2).

        THE ONE DOOR: first grants, renewals, forced refreshes and the relay's
        re-ask after an outage all arrive here, so what may be lent is decided
        once. Only the App or a token GitHub confirmed as fine-grained is served;
        a ``gh`` login and every other kind of token are refused by name, which a
        borrower holding an older lend meets at its next ask.

        The source and repository policy are resolved at every serve. The token
        arm returns the token itself with ``refreshed: false`` and NO lender
        registration — nothing was minted here, so there is no window-end DELETE to
        schedule, and the revocation receipt says why. A configured-but-broken
        source refuses BY NAME rather than falling through to another one.
        """
        common: dict[str, Any] = {
            "key": key,
            "owner_device": self.self_device,
            "owner_device_name": self.self_device_name,
        }
        if holder_scope != "device":
            # ``grant()`` refuses this before any work; this is the resolver's own
            # belt — nothing is minted for a row that claims a bound that exists.
            return BrokerError(
                code=github_app.CODE_DEVICE_SCOPE,
                message="this key is device-scoped; the placement row that asked is not",
                **common,
            )
        scope_refusal = self._github_scope_refusal(key, by)
        if scope_refusal is not None:
            return scope_refusal
        try:
            lend = await self._github_source.resolve(self.root, self._github_minter)
        except SourceBusy:
            denied = self._github_timeout_denial(key, by)
            if denied is not None:
                return denied
            logger.warning(
                "credential GitHub source deadline: %s",
                {**self._loop.diagnostics(), **self._github_source.diagnostics()},
            )
            return BrokerError(
                code="owner_busy",
                retry_after_ms=250,
                message="this device could not read its GitHub login in time; retry shortly",
                **common,
            )
        except github_app.GithubTokenError as exc:
            if exc.kind == "absent":
                # A race with the presence probe (the secret was removed between
                # describe and read): the honest answer is an empty ladder's.
                return BrokerError(
                    code="no_local_credential", message=github_app.no_source_message(), **common
                )
            return BrokerError(
                code=github_app.token_refusal_code(exc.kind),
                retry_after_ms=30_000 if exc.kind == "unverified" else 0,
                message=str(exc),
                **common,
            )
        if lend.source == github_app.SOURCE_APP:
            return self._note_lent_hold(
                key,
                by,
                await self._serve_github_app(key=key, provider=provider, by=by, common=common),
            )
        if lend.source == github_app.SOURCE_UNREADABLE:
            # THE LADDER STOPS HERE (M1): the store exists but cannot be read, so
            # what the operator set up in it is unknown.
            return BrokerError(
                code=github_app.CODE_STORE_UNREADABLE,
                message=(
                    "the secret store on this device exists but could not be read, so the "
                    "GitHub source ladder cannot be resolved — nothing was lent (repair or "
                    "restore the store on this device; the network guide has the ladder)"
                ),
                **common,
            )
        if lend.source == github_app.SOURCE_GH:
            return BrokerError(
                code=github_app.CODE_LIMITED_TOKEN_REQUIRED,
                message=github_app.limited_token_required_message(),
                **common,
            )
        if lend.source == github_app.SOURCE_TOKEN:
            designated = lend.designated
            if designated is None:
                return BrokerError(
                    code="internal",
                    message="GitHub repository scope could not be verified",
                    **common,
                )
            # A token is narrowed by the borrower's helper ALONE (§3.4), so the
            # list it enforces must be a real one: the explicit designation, or
            # what THIS token can push to minus opt-outs. An unavailable list
            # refuses here instead of lending a token whose helper would then
            # refuse every push without saying why.
            refusal = self._github_designation_refusal(
                designated,
                limit=github_app.MAX_DESIGNATED_REPOSITORIES,
                common=common,
                allow_explicit_clear=True,
            )
            if refusal is not None:
                return refusal
            # Extraction already in flight cannot be undone, but a newly
            # persisted reduction must prevent constructing/emitting its grant.
            scope_refusal = self._github_scope_refusal(key, by)
            if scope_refusal is not None:
                return scope_refusal
            return self._note_lent_hold(
                key,
                by,
                self._grant_from_owner_token(
                    token=lend.token,
                    expires=lend.expires,
                    key=key,
                    provider=provider,
                    common=common,
                    repositories=designated.repositories,
                ),
            )
        return BrokerError(
            code="no_local_credential", message=github_app.no_source_message(), **common
        )

    def _note_lent_hold(self, key: str, holder: str, outcome: Any) -> Any:
        """Remember the hold a GitHub grant was lent with; return ``outcome`` unchanged."""
        until = int(getattr(outcome, "hold_until_ms", 0) or 0)
        if until:
            now_ms = int(time.time() * 1000)
            with self._lent_github_lock:
                # Pruned on write: an ended hold says nothing a receipt needs.
                for pair in [p for p, end in self._lent_github_holds.items() if end <= now_ms]:
                    del self._lent_github_holds[pair]
                current = self._lent_github_holds.get((key, holder), 0)
                self._lent_github_holds[(key, holder)] = max(current, until)
        return outcome

    def lent_hold_until_ms(self, key: str, holder: str) -> int:
        """The latest hold end of a GitHub grant lent to ``holder`` still running, or ``0``."""
        with self._lent_github_lock:
            until = self._lent_github_holds.get((key, holder), 0)
        return until if until > int(time.time() * 1000) else 0

    async def _serve_github_custody(
        self, *, key: str, provider: str, by: str, common: dict[str, Any]
    ) -> Any:
        """Serve the installation token the lease service minted under custody.

        Single-refresher arm (design §4.6.2/§4.6.5): the server holds the App
        PEM and mints the 1 h installation token; this device must not mint
        locally. The local repository designation is still computed and enforced
        as the grant's narrowing (MAJOR 5) — the cloud-minted installation token
        cannot be narrowed server-side, so the borrower-side helper receives the
        same explicit allow-list the local App arm would have minted to. The token
        is granted under the same ceiling/hold arithmetic and registered with the
        lender so revoke still kills it. Never logs the token.
        """
        from local_operator.remote_compute.credential_lease_custody import (
            CustodyError,
            resolve_custody_bearer,
        )

        try:
            app = github_app.read_app_key(self.root)
        except github_app.GithubAppKeyError as exc:
            if exc.kind == "absent":
                return BrokerError(
                    code="no_local_credential",
                    message=github_app.no_source_message(),
                    **common,
                )
            return BrokerError(code=github_app.CODE_APP_UNUSABLE, message=str(exc), **common)
        lender = self._lender()
        designated = await asyncio.get_running_loop().run_in_executor(
            None,
            functools.partial(
                github_app.designation,
                self.root,
                source=github_app.SOURCE_APP,
                app=app,
                minter=lender.minter,
            ),
        )
        refusal = self._github_designation_refusal(
            designated, limit=github_app.APP_MINT_MAX_REPOSITORIES, common=common
        )
        if refusal is not None:
            return refusal
        repositories = designated.repositories
        scope_refusal = self._github_scope_refusal(key, by)
        if scope_refusal is not None:
            return scope_refusal
        try:
            bearer = await resolve_custody_bearer(github_app.GITHUB_KEY, config_dir=self.root)
        except CustodyError as exc:
            return BrokerError(
                code="refresh_failed",
                retry_after_ms=30_000,
                message=str(exc),
                **common,
            )
        except Exception as exc:  # noqa: BLE001 — class only, never the bearer
            logger.warning("github custody bearer failed: %s", type(exc).__name__)
            return BrokerError(
                code="refresh_failed",
                retry_after_ms=30_000,
                message="the Radient Cloud credential lease service could not mint a GitHub token",
                **common,
            )
        try:
            from local_operator.remote_compute.credential_lease_custody import (
                parse_iso_epoch,
            )

            expires_epoch = parse_iso_epoch(bearer.expires_at)
        except Exception:  # noqa: BLE001
            expires_epoch = None
        expires_ms = int(expires_epoch * 1000) if expires_epoch else 0
        now_ms = int(time.time() * 1000)
        ttl_ms = int(_grant_ttl_s(self.root) * 1000)
        ceiling = now_ms + ttl_ms
        grant_exp = min(expires_ms, ceiling) if expires_ms else ceiling
        grant = Grant(
            access_token=bearer.access_token,
            kind="bearer",
            token_expires_at_ms=expires_ms,
            lent_source=github_app.SOURCE_APP,
            grant_expires_at_ms=grant_exp,
            hold_until_ms=_offline_hold_until_ms(self.root, now_ms, expires_ms, grant_exp),
            credential_ref=CredentialRef(
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
                provider=provider or github_app.GITHUB_KEY,
                kind=github_app.GITHUB_KIND,
                credential_id=synthetic_credential_id(key, self.self_device),
            ),
            served_by=self.self_device,
            refreshed=True,
            scope=GrantScope(kind="device", session_id=""),
            identity={},
            narrowing=_app_arm_narrowing(self.root, repositories),
            grant_id=f"g_{os.urandom(8).hex()}",
        )
        try:
            lender.register(
                key=key,
                holder=by,
                grant_id=grant.grant_id,
                token=bearer.access_token,
                revoke_at_ms=grant.hold_until_ms or grant_exp,
                token_exp_ms=expires_ms,
            )
        except Exception:  # noqa: BLE001 — registration is cleanup, the grant still stands
            logger.debug("github custody lender registration failed", exc_info=True)
        return grant

    async def _serve_github_app(
        self, *, key: str, provider: str, by: str, common: dict[str, Any]
    ) -> Any:
        """Mint one installation token from the owner's GitHub App (§D3/D4).

        The ladder's strongest arm, unchanged from before the ladder existed:
        unlike every provider path it touches no ``auth.db`` row — the bearer
        is minted on the wire, and it is registered with the revoker BEFORE it
        is returned, so a token whose reply never reaches the borrower is still
        revoked at its window end. The mint is blocking HTTP and runs off this
        loop through the broker's executor — a stuck GitHub must not stall the
        relay (the same reason the MCP refresh leaves the loop for its lock).

        While a Radient Cloud ``refresh_custody`` lease holds the GitHub App key
        the lease service is the single minter (design §4.6.2/§4.6.5): this
        device consumes the server-minted installation token from the bearer
        route instead of minting locally.
        """
        scope_refusal = self._github_scope_refusal(key, by)
        if scope_refusal is not None:
            return scope_refusal
        from local_operator.remote_compute.credential_lease_custody import (
            CustodyRegistryUnavailable,
            custody_entry_for_key,
        )

        try:
            custody = custody_entry_for_key(github_app.GITHUB_KEY, self.root)
        except CustodyRegistryUnavailable:
            # Fail closed (S-5): an unreadable registry is not "no custody".
            return BrokerError(
                code="refresh_failed",
                retry_after_ms=30_000,
                message=(
                    "the credential custody registry on this device is unreadable; "
                    "refusing to mint a GitHub App token"
                ),
                **common,
            )
        except Exception:  # noqa: BLE001 — no custody module => local path
            custody = None
        if custody is not None and custody.state == "active":
            return await self._serve_github_custody(
                key=key, provider=provider, by=by, common=common
            )
        try:
            app = github_app.read_app_key(self.root)
        except github_app.GithubAppKeyError as exc:
            if exc.kind == "absent":
                return BrokerError(
                    code="no_local_credential",
                    message=github_app.no_source_message(),
                    **common,
                )
            return BrokerError(code=github_app.CODE_APP_UNUSABLE, message=str(exc), **common)
        lender = self._lender()
        # THE DESIGNATION IS ENUMERATED WHEN UNSET (operator decision 2026-11-12):
        # every repository the installation covers, minus the operator's opt-outs,
        # as an explicit list. It may walk GitHub's API, so it runs off this loop
        # like the mint. The App mint below is narrowed to exactly this list.
        designated = await asyncio.get_running_loop().run_in_executor(
            None,
            functools.partial(
                github_app.designation,
                self.root,
                source=github_app.SOURCE_APP,
                app=app,
                minter=lender.minter,
            ),
        )
        refusal = self._github_designation_refusal(
            designated, limit=github_app.APP_MINT_MAX_REPOSITORIES, common=common
        )
        if refusal is not None:
            return refusal
        repositories = designated.repositories
        # Recheck after local configuration reads, immediately before external
        # work. A revoke racing an already-started mint cannot retract that
        # request; registration still arranges cleanup and final grant() denial
        # prevents emission. That in-flight limit is not a zero-mint claim.
        scope_refusal = self._github_scope_refusal(key, by)
        if scope_refusal is not None:
            return scope_refusal
        try:
            minted = await asyncio.get_running_loop().run_in_executor(
                None, lender.mint, app, repositories
            )
        except github_app.GithubApiError as exc:
            if exc.kind == "auth":
                return BrokerError(code=github_app.CODE_APP_UNUSABLE, message=str(exc), **common)
            if exc.kind == "coverage":
                return BrokerError(code=github_app.CODE_REPO_REFUSED, message=str(exc), **common)
            return BrokerError(
                code="refresh_failed", retry_after_ms=30_000, message=str(exc), **common
            )
        now_ms = int(time.time() * 1000)
        ttl_ms = int(_grant_ttl_s(self.root) * 1000)
        ceiling = now_ms + ttl_ms
        grant_exp = min(minted.expires_at_ms, ceiling) if minted.expires_at_ms else ceiling
        grant = Grant(
            access_token=minted.token,
            kind="bearer",
            token_expires_at_ms=minted.expires_at_ms,
            lent_source=github_app.SOURCE_APP,
            grant_expires_at_ms=grant_exp,
            # The borrower holds this token through the offline hold (2026-11-14,
            # "Yes, GitHub and MCP"); for the App arm the hold ends at the token's
            # own 1 h ceiling, never past it (``_offline_hold_until_ms``).
            hold_until_ms=_offline_hold_until_ms(
                self.root, now_ms, minted.expires_at_ms, grant_exp
            ),
            credential_ref=CredentialRef(
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
                provider=provider or github_app.GITHUB_KEY,
                # The wire kind the revocation receipt and the borrower branch on.
                kind=github_app.GITHUB_KIND,
                # No row anywhere, so the credential's id is the synthetic one the
                # borrower path already uses for "not a local row".
                credential_id=synthetic_credential_id(key, self.self_device),
            ),
            served_by=self.self_device,
            # Minted during THIS request by construction — the flag is an
            # observation on the provider paths and a fact here.
            refreshed=True,
            scope=GrantScope(kind="device", session_id=""),
            identity={},
            # THE DELIVERY (§3.4): the allow-list this mint was narrowed to
            # travels WITH the bearer, so the borrower materialises the same
            # bound the token carries (github.remember_delivered_repositories).
            narrowing=_app_arm_narrowing(self.root, repositories),
            grant_id=f"g_{os.urandom(8).hex()}",
        )
        lender.register(
            key=key,
            holder=by,
            grant_id=grant.grant_id,
            token=minted.token,
            # THE SCHEDULED DELETE FIRES AT THE HOLD END, NOT THE GRANT WINDOW
            # (2026-11-14): a node that keeps serving this token from the offline
            # hold after the 15-minute window would otherwise be handed a token its
            # owner had already killed. For the App arm the hold end IS the token's
            # 1 h ceiling, so in practice the token lives its hour unless revoked
            # early. ``credential revoke`` and a panic still DELETE at once
            # (``revoke_outstanding`` / ``revoke_all_outstanding``).
            revoke_at_ms=grant.hold_until_ms or grant_exp,
            token_exp_ms=minted.expires_at_ms,
        )
        return grant

    def _github_designation_refusal(
        self,
        designated: Any,
        *,
        limit: int,
        common: dict[str, Any],
        allow_explicit_clear: bool = False,
    ) -> Any:
        """The refusal for a designation that cannot be lent, or ``None``.

        Empty is refused with the designation's own reason (never "no
        narrowing"). Over ``limit`` is refused rather than cut: the App mint
        takes at most :data:`github.APP_MINT_MAX_REPOSITORIES`, the wire carries
        at most :data:`github.MAX_DESIGNATED_REPOSITORIES`, and a truncated list
        would lend for a different set than the one the operator was shown.
        """
        if not designated.repositories:
            # Token arms retain #3841's explicit refuse-all delivery after a
            # previously lent hand-picked list is cleared. Do not confuse that
            # with all opt-outs (listed is nonempty), or let an App mint an
            # installation-wide token: only token arms opt into this branch.
            if (
                allow_explicit_clear
                and designated.origin == github_app.ORIGIN_EXPLICIT
                and not designated.listed
            ):
                return None
            return BrokerError(
                code=github_app.CODE_REPOSITORIES_UNSET,
                message=designated.refusal(),
                **common,
            )
        count = len(designated.repositories)
        if count > limit:
            return BrokerError(
                code=github_app.CODE_REPOSITORIES_OVERFLOW,
                # A DETAIL, not a sentence: the borrower's catalogue wraps it in the
                # remedy (messages.py), so it names no device and no remedy itself —
                # the old self-contained sentence was rendered twice (QA F1).
                message=github_app.designation_overflow_text(count, limit),
                **common,
            )
        return None

    def _grant_from_owner_token(
        self,
        *,
        token: str,
        expires: str,
        key: str,
        provider: str,
        common: dict[str, Any],
        repositories: Sequence[str],
    ) -> Any:
        """The Grant the token arm serves: NO registration and no server-side revoke.

        ``refreshed: false`` is a fact here, not an observation — nothing was
        minted or rotated by this serve; the value is whatever the owner's
        source holds at this instant, re-read on every serve (§3.3).
        ``token_expires_at_ms`` stays ``0``: borrowers of every version read a
        non-zero value there as "an App token GitHub can revoke"
        (``github.is_installation_grant``). The date GitHub stated travels in
        ``lent_expires`` as information, and shortens the hold below. The grant
        window is what lop promises about ITS OWN hand-off, not what the token
        promises.
        """
        from local_operator.network.credentials import github_token_hold_s

        now_ms = int(time.time() * 1000)
        ttl_ms = int(_grant_ttl_s(self.root) * 1000)
        ends_ms = int(github_app.expires_at(expires) * 1000)
        return Grant(
            access_token=token,
            kind="bearer",
            token_expires_at_ms=0,
            lent_source=github_app.SOURCE_TOKEN,
            lent_expires=expires,
            grant_expires_at_ms=now_ms + ttl_ms,
            # A PAT has no revoke endpoint, so its hold has its own
            # cap (``github_token_hold_s``, default = the whole hold — the operator's
            # "Full 24 h for personal tokens too", 2026-11-14). ``min`` so the cap can
            # only shorten what ``_offline_hold_until_ms`` states.
            hold_until_ms=min(
                _offline_hold_until_ms(self.root, now_ms, ends_ms, now_ms + ttl_ms),
                max(now_ms + int(github_token_hold_s(self.root) * 1000), now_ms + ttl_ms),
            ),
            credential_ref=CredentialRef(
                owner_device=self.self_device,
                owner_device_name=self.self_device_name,
                provider=provider or github_app.GITHUB_KEY,
                kind=github_app.GITHUB_KIND,
                # No row anywhere, so the credential's id is the synthetic one
                # the borrower path already uses for "not a local row".
                credential_id=synthetic_credential_id(key, self.self_device),
            ),
            served_by=self.self_device,
            refreshed=False,
            scope=GrantScope(kind="device", session_id=""),
            identity={},
            # §3.4's bound for the token arms is the helper's allow-list ALONE,
            # so it must reach the helper's device too (see _serve_github_app's
            # note on delivery). Use the resolved enumeration/opt-out result,
            # not a second config-only list, with #3841's digest/generation and
            # explicit-clear bookkeeping preserved.
            narrowing=_token_arm_narrowing(self.root, repositories),
            grant_id=f"g_{os.urandom(8).hex()}",
        )

    # -- report -------------------------------------------------------------

    def report(self, link: Any, frame: dict[str, Any]) -> dict[str, Any]:
        """Attribute a failure a borrower observed, WITHOUT touching the login.

        The three arms and their bounds are this module's docstring. The one thing
        worth repeating in the code: there is no ``rotate_sibling`` here, and adding
        one is the single change that would let a peer's bad 401 log the operator
        out of every device.

        ``credential_id`` IS A CLAIM, CHECKED AGAINST THIS DEVICE'S OWN ID SPACE
        (audit Q5 #4). The arms act on the named row only when it is one this device
        really has for the key; an absent field keeps the pre-existing first-row
        pick, so an older peer behaves exactly as it did.
        """
        key = str(frame.get("key") or "")
        failure = str(frame.get("failure") or "")
        reported_id = peer_int(frame.get("credential_id"))
        by, refused = self._caller(link, frame, key, key)
        if refused is not None:
            return refused
        if failure in REPAIR_FAILURES:
            # THE OPENING WORDS ARE THIS DEVICE'S OWN VERDICTS, NEVER A PEER'S CLAIM
            # (owner-relogin design §3.5). ``repair.open_reports`` opens a repair —
            # and now raises a high-priority inbox item here — on exactly these
            # words, and this row is written before the holder check below, from a
            # field any authenticated member fills in. Recorded verbatim, a peer
            # could ask THIS operator to sign in again whenever it liked. No honest
            # borrower sends either word (``client.serve_report`` sends what its
            # bearer observed), so the claim keeps its value under a prefix the
            # predicate cannot match: still in the log for an incident review, and
            # answered by the ``noted`` arm below like any unclassified failure.
            failure = f"peer_claimed:{failure}"
        self._audit(
            "credential.report",
            actor=self.self_device,
            subject=by,
            session_id=str(frame.get("for_session") or ""),
            detail={
                "credential_key": key,
                "act": self.self_device,
                "sub": by,
                "failure": failure,
            },
        )
        entry = self._entry(key)
        if entry is None or entry.owner_device != self.self_device or not entry.is_holder(by):
            return {"kind": "error", "code": "not_a_holder", "key": key}
        if failure == "grant_dead":
            # §3.5 step 3 (R1-5): the DELEGATED NODE told us the family moved. Stop
            # serving and refreshing this login here too, and say so — the whole
            # reason the report exists is that the owner cannot otherwise tell a
            # stopped family from an unreachable node.
            return self._family_moved_report(key, entry, by, frame)
        if failure == "quota":
            return self._remote_quota_block(key, entry, by, frame, reported_id=reported_id)
        if failure in ("invalid", "unauthorized", "copy_stale"):
            # ``copy_stale`` (S4) rides the same arm as the ordinary 401: a copy
            # upstream rejects is a value the owner may be able to refresh at
            # its source, and the announce pass carries whatever the refresh
            # produced to the holder on its next contact. Its own name in the
            # audit keeps the two failure stories distinguishable.
            return self._one_owner_refresh(key, entry, by, reason=failure, reported_id=reported_id)
        # Anything else — ``unavailable`` (a provider 5xx/529 overload), ``failed`` —
        # is audited above and changes nothing: a provider-side fault is not evidence
        # against the credential, and the owner's own rotation only DEPRIORITISES on
        # it, which is routing state a peer must not move (§2.1).
        return {"kind": "ack", "key": key, "action": "noted"}

    def _family_moved_report(
        self, key: str, entry: CredentialPlacementEntry, by: str, frame: dict[str, Any]
    ) -> dict[str, Any]:
        """Apply a delegated node's family-moved report to this device's own row.

        BOUND TO THE DELEGATION, deliberately: only the device the live record
        names may stop this login, and the record is read from the row (another
        process may have minted or revoked it since this broker started). A report
        from any other peer is refused rather than honoured — otherwise any holder
        could log the owner out of a login by claiming its family moved.
        """
        store = self._auth_store_instance()
        row_id = self._credential_id_for(key)
        record = store.refresh_delegate_record(row_id) if row_id is not None else None
        if row_id is None or record is None or str(record.get("device") or "") != by:
            return {"kind": "error", "code": "not_authorised", "key": key}
        store.mark_family_moved(row_id)
        self._audit(
            "credential.refresh_family_moved",
            credential_key=key,
            act=self.self_device,
            sub=by,
            grant_id=str(record.get("grant_id") or ""),
            epoch=int(record.get("epoch") or 0),
            cause=str(frame.get("cause") or "family_moved"),
        )
        return {"kind": "ack", "key": key, "action": "family_moved", "stopped": True}

    def _remote_quota_block(
        self,
        key: str,
        entry: CredentialPlacementEntry,
        by: str,
        frame: dict[str, Any],
        *,
        reported_id: int = 0,
    ) -> dict[str, Any]:
        """A peer's 429 as AT MOST a short, family-scoped, rate-limited block (F3).

        Each bound closes a reproduced lock-out:

        * **Never account-wide.** An account-wide block is what took the owner's OWN
          session off its login for an hour on one report with no model. A report
          whose scope cannot be carried faithfully — no model, or a family this
          device's registry does not know — is NOTED, never widened: the block READ
          matches a scope by substring (``is_blocked_for_model``), so an unknown or
          short slug could stop far more than the family it names.
        * **The owner's duration, not the peer's.** The block is ALWAYS
          :data:`REMOTE_QUOTA_BLOCK_MAX_MS`, and ``retry_after_ms`` is not read at all.
          The owner's own path writes ``max(60 s, retry_after)``, so 60 s is the
          shortest block it would write on its own evidence; honouring a smaller claim
          went below that, and a non-numeric one crashed this arm after it had spent
          the holder's slot (review round 2, m1).
        * **Never over a live block.** A family already out of rotation — on the
          owner's own evidence or an earlier report — is left exactly as it is. The
          store's write is an unconditional upsert, so writing here rewrote a 45-minute
          block the owner had measured down to the peer's 1 s (review round 2, m2). A
          second-hand report may start a short block; it never shortens or extends one.
        * **Once per holder per window.** :data:`REPORT_BLOCK_MIN_INTERVAL_S`.
        """
        if is_mcp_key(key):
            return {"kind": "ack", "key": key, "action": "noted", "reason": "unscoped"}
        scope = remote_block_scope(
            str(frame.get("block_scope") or ""), str(frame.get("model_id") or "")
        )
        if not scope:
            return {"kind": "ack", "key": key, "action": "noted", "reason": "unscoped"}
        credential_id = self._credential_id_for(key, reported_id)
        if credential_id is None:
            return {"kind": "ack", "key": key, "action": "noted"}
        now = time.monotonic()
        slot = (by, credential_id)
        with self._report_lock:
            last = self._report_blocked.get(slot)
            if last is not None and now - last < REPORT_BLOCK_MIN_INTERVAL_S:
                return {"kind": "ack", "key": key, "action": "coalesced"}
            self._report_blocked[slot] = now
        block_ms = REMOTE_QUOTA_BLOCK_MAX_MS
        store = self._auth_store_instance()
        try:
            # ``is_blocked_for_model`` matches a scoped block by its slug appearing in
            # the model id, so asking with the bare slug is exactly "is a block for
            # THIS family (or the whole account) live now" — the read the owner's own
            # routing uses, so the two cannot disagree about what counts as blocked.
            if store.is_blocked_for_model(
                credential_id, entry.provider, scope.removeprefix("model:")
            ):
                return {"kind": "ack", "key": key, "action": "noted", "reason": "already_blocked"}
            store.block_credential(
                credential_id, entry.provider, block_scope=scope, block_ms=block_ms
            )
        except Exception:  # noqa: BLE001 — a failed block is not a failed turn
            return {"kind": "ack", "key": key, "action": "noted"}
        return {
            "kind": "ack",
            "key": key,
            "action": "blocked",
            "scope": scope,
            "block_ms": block_ms,
        }

    def _one_owner_refresh(
        self,
        key: str,
        entry: CredentialPlacementEntry,
        by: str,
        *,
        reason: str,
        reported_id: int = 0,
    ) -> dict[str, Any]:
        """AT MOST ONE owner-side refresh per credential per report window.

        The owner decides what a 401 means for its own row. If the IdP really has
        refused the grant, the owner's OWN resolve raises ``CredentialInvalidError``
        and the tombstone is written by the path that already writes it — not by a
        peer's observation.
        """
        credential_id = self._credential_id_for(key, reported_id)
        if credential_id is None:
            return {"kind": "ack", "key": key, "action": "noted"}
        material = self._login_material(credential_id)
        now = time.monotonic()
        # ``None`` MEANS "NEVER REFRESHED", and it is checked as such (review round 3,
        # F1). A ``0.0`` default read as "refreshed at clock zero", and ``monotonic``
        # counts from boot: on any host up for less than the window — a fresh CI
        # runner, a laptop just after a reboot — the FIRST report was coalesced and
        # nothing was refreshed. The same ``is not None`` guard the block arm uses.
        with self._report_lock:
            slot = self._report_slot(credential_id, material)
            last = self._report_refreshed.get(slot)
            if last is not None and now - last < REPORT_REFRESH_MIN_INTERVAL_S:
                return {"kind": "ack", "key": key, "action": "coalesced"}
            # ONE ENTRY PER ROW: the previous sign-in's window can never be read
            # again (that material is gone), so keeping it would grow this map by an
            # entry per re-login for the life of the process.
            stale = [k for k in self._report_refreshed if k[0] == credential_id and k != slot]
            for gone in stale:
                del self._report_refreshed[gone]
            self._report_refreshed[slot] = now
        # THE REPLY IS WHAT THE REFRESH DID, judged by the stored bearer (mesh perf
        # matrix, 15/15). The old arm answered ``refreshed`` whatever happened, and on
        # a token the owner's clock still called live the probe never POSTed — so the
        # borrower was told the fix was in while the owner kept lending the refused
        # bearer, and every report for the next window was ``coalesced``. Comparing
        # the row's bearer before and after is the one observation that separates "a
        # new token exists" from "the refresh declined" or "a sibling's refresh beat
        # us to the lease and the row already holds a new one" (both honest
        # outcomes, and the second still counts as refreshed: the next borrow gets
        # the new token either way).
        before = self._stored_bearer(credential_id)
        failure: BaseException | None = None
        try:
            self._loop.submit(
                self._owner_refresh(key, credential_id),
                timeout=max(1.0, self._op_deadline_s - HANDLER_WAIT_MARGIN_S),
            )
        except Exception as exc:  # noqa: BLE001 — classified into the reply below
            failure = exc
        self._audit(
            "credential.refresh",
            actor=self.self_device,
            subject=by,
            detail={
                "credential_key": key,
                "act": self.self_device,
                "sub": by,
                "cause": reason,
            },
        )
        # WHAT THE PROBE FOUND, after the row that proves it was spent (owner-relogin
        # design §3.5, gap 1). A dead grant is believed only on the IdP's OWN
        # verdict: the tombstone the store persists on ``invalid_grant`` (the MCP
        # probe's only signal — ``ensure_mcp_oauth_fresh`` never raises), or an
        # ``InvalidGrantError`` in the provider probe's cause chain. NOT on
        # ``CredentialInvalidError`` as such (#3560 review M2): the store also raises
        # it for refusals it makes ON ITS OWN, with no IdP consulted — a forced
        # refresh of a ``meta-muse`` key, whose account bearer was discarded at mint,
        # raises before any POST — and recording ``reauth_required`` from that would
        # let a peer's observation open a repair on the owner. A transient outage —
        # a 5xx, a refused connection, this probe timing out — never reads as "sign
        # in again" either. Same authority as before: one probe per credential per
        # window, and the probe's RESULT is what is newly recorded.
        from local_operator.providers.auth_store import CredentialInvalidError

        grant_dead = self._grant_is_tombstoned(key, credential_id) or _caused_by_invalid_grant(
            failure
        )
        if grant_dead:
            self._record_reauth_required(key, by)
        common: dict[str, Any] = {
            "kind": "ack",
            "key": key,
            "owner_device": self.self_device,
            "owner_device_name": self.self_device_name,
        }
        if grant_dead:
            # Only a login ON THE OWNER revives a grant the IdP refused, so the remedy
            # names the owner's command (the same spelling the repair notice uses).
            # The window stamped above keeps a borrower that keeps failing from
            # turning this into a POST per report against the owner's IdP.
            return {
                **common,
                "action": "refresh_failed",
                "code": "grant_invalid",
                "remedy": repair_command(key),
            }
        if isinstance(failure, CredentialInvalidError):
            # The owner's store refused to refresh this row by its own rule (a key
            # with no refresh, a delegation that ended, a family that moved). Not an
            # IdP verdict, so nothing is recorded and no remedy is claimed; and not
            # transient, so no retry time is offered either.
            return {
                **common,
                "action": "refresh_failed",
                "code": "not_refreshable",
                "message": failure.__class__.__name__,
            }
        if failure is not None:
            # A transport fault or this wait timing out: a retry can fix it, but not
            # a report retry inside the window, which is coalesced, so the reply
            # carries the earliest moment another report can provoke a refresh.
            return {
                **common,
                "action": "refresh_failed",
                "code": "refresh_failed",
                "retry_after_ms": int(REPORT_REFRESH_MIN_INTERVAL_S * 1000),
                "message": failure.__class__.__name__,
            }
        after = self._stored_bearer(credential_id)
        if after and after != before:
            return {**common, "action": "refreshed"}
        # Nothing new was obtained and nothing failed: the store declined (an
        # unsettled send holding the refresh off, a row that is gone or disabled, or
        # an MCP row whose refresh has no force). The reply says so, and the
        # borrower acts on it: ``client._note_refresh_outcome`` turns this (and
        # every ``refresh_failed``) into a held refusal naming this device and its
        # login command, and stops reporting until ``retry_after_ms`` passes.
        return {**common, "action": "unchanged"}

    def _login_material(self, credential_id: int) -> str:
        """Which SIGN-IN of a row this is — the report window's key (#3616 QA follow-up).

        A row keeps its id when the operator signs in again on this device, so the
        id alone cannot tell new material from the same material. ``login_incarnation``
        can: the store mints it on an INTERACTIVE write that replaces the payload
        wholesale, and never on a refresh — which is exactly the distinction the
        window needs, because a report itself provokes a refresh and must not thereby
        open a new window. The alternatives are dishonest in both directions: the
        bearer and ``updated_at`` both move on a rotation, so keying on either would
        turn every report into a fresh window and drop the bound §2.3 exists for.

        ``""`` means "the sign-in could not be read THIS time" — a store that raised
        (the accessor answers ``None`` on any ``sqlite3.Error``), a row written before
        the column existed, or an MCP row (whose refresh also writes through
        ``upsert``, so its incarnation can never attest). It is NOT a third sign-in:
        the row has one at a time, and :meth:`_report_slot` folds an unreadable read
        back into the window the row already has, so one flapped read cannot earn a
        second probe inside one window (#3616 review M1). Nothing secret is read: the
        accessor answers from the bookkeeping column, not from the credential material.
        """
        try:
            store = self._auth_store_instance()
            read = getattr(store, "native_login_incarnation", None)
            if not callable(read):
                return ""
            return str(read(credential_id) or "")
        except Exception:  # noqa: BLE001 — an unknown sign-in is not a new one
            return ""

    def _report_slot(self, credential_id: int, material: str) -> tuple[int, str]:
        """The ONE window entry a report for this row belongs to (#3616 review M1).

        ``material == ""`` is a failed READ of the row's sign-in, not a sign-in of
        its own — nothing about the credential changed between two reads of the same
        row. Treated as a third key it becomes a bug: an unreadable read takes a slot
        the next readable read then sweeps, and the following report is inside a
        window that was opened twice, so it probes the IdP again inside
        ``REPORT_REFRESH_MIN_INTERVAL_S``. Both directions are handled here, because a
        flap can land on either side of the first report of a window:

        * a read that FAILED joins the newest entry the row already has, and never
          evicts a named sign-in;
        * a read that SUCCEEDS and finds only the placeholder entry RELABELS that
          entry (keeping its timestamp) instead of starting a second window — the
          placeholder was this same sign-in, read before the store could name it.

        So a flap costs at most one window, which is what the per-row key this
        replaced always gave. Caller holds ``_report_lock``: this both reads and
        rewrites the map.
        """
        mine = {k: v for k, v in self._report_refreshed.items() if k[0] == credential_id}
        placeholder = (credential_id, "")
        if not material:
            if not mine:
                return placeholder
            return max(mine, key=lambda k: mine[k])
        if list(mine) == [placeholder]:
            # RELABEL IN PLACE. Dropping the placeholder and stamping the named entry
            # fresh would give this window a second life; carrying the stamp over is
            # what makes the two reads one window.
            stamp = mine[placeholder]
            del self._report_refreshed[placeholder]
            self._report_refreshed[(credential_id, material)] = stamp
        return (credential_id, material)

    def _stored_bearer(self, credential_id: int) -> str:
        """The bearer the owner's row holds right now, ``""`` when unreadable.

        Compared, never returned or logged: it is what tells ``refreshed`` from
        ``unchanged`` above. Provider rows keep it in ``access``; an MCP row keeps
        the SDK's token model under ``tokens``.
        """
        try:
            row = self._auth_store_instance().get_credential(credential_id)
        except Exception:  # noqa: BLE001 — unreadable reads as "no new token"
            return ""
        data = getattr(row, "data", None)
        if not isinstance(data, dict):
            return ""
        tokens = data.get("tokens")
        if isinstance(tokens, dict):
            return str(tokens.get("access_token") or "")
        return str(data.get("access") or "")

    def _grant_is_tombstoned(self, key: str, credential_id: int) -> bool:
        """Whether this device's own row for ``key`` carries the IdP's dead-grant verdict.

        Read-only, no POST: the provider store's ``grant_is_dead`` and the MCP
        grant marker's ``is_dead`` are the two persisted forms of the same verdict
        (``GRANT_DEAD_AT_KEY``). An unreadable store answers ``False`` — the side
        that writes nothing, because a notice that a login is dead must never rest
        on a read that failed.
        """
        try:
            store = self._auth_store_instance()
            if is_mcp_key(key):
                from local_operator.mcp.auth import McpTokenStorage

                marker = McpTokenStorage(mcp_url_from_key(key), store).grant_marker()
                return marker is not None and bool(marker.is_dead)
            return bool(store.grant_is_dead(credential_id))
        except Exception:  # noqa: BLE001 — unknown is "not proven dead"
            return False

    def _lendable_grant_is_dead(self, provider: str, excluded_ids: tuple[int, ...]) -> bool:
        """Whether a provider row this resolve could lend carries the IdP's dead verdict.

        Rows the holder's exclusions hid are not this borrower's to wait on, so they
        are skipped; an unreadable store answers ``False`` (nothing proven dead).
        """
        try:
            store = self._auth_store_instance()
            hidden = set(excluded_ids)
            return any(
                store.grant_is_dead(int(row.id))
                for row in store.list_credentials(provider)
                if int(row.id) not in hidden
            )
        except Exception:  # noqa: BLE001 — unknown is "not proven dead"
            return False

    def _record_reauth_required(self, key: str, by: str, *, for_session: str = "") -> None:
        """The owner's own ``credential.report {failure: reauth_required}`` row.

        The record ``repair.open_reports`` folds into the doctor row and the inbox
        item: "only a fresh sign-in HERE helps, and ``by`` is the device that
        found out". Same call shape as the ``interactive_required`` row
        ``_resolve_mcp`` writes. FIRE-AND-FORGET by construction — ``_audit``
        swallows a failed write — so a lost row costs the notice, never the
        refusal or the ack it rides beside; the next failing borrow writes another.
        ``by`` is the requesting peer on every caller (the report arm, the
        classifier, the provider's empty answer); without one there is no borrower
        to name, and nothing is written.
        """
        if not by:
            return
        self._audit(
            "credential.report",
            actor=self.self_device,
            subject=by,
            session_id=for_session,
            detail={
                "credential_key": key,
                "act": self.self_device,
                "sub": by,
                "failure": "reauth_required",
            },
        )

    async def _owner_refresh(self, key: str, credential_id: int) -> Any:
        """The owner's OWN refresh for ``key``: the provider store's, or MCP's.

        MCP rows are not provider rows — ``AuthStore.ensure_oauth_fresh`` has no
        provider definition for ``mcp-oauth`` — so an MCP report runs the same
        ``ensure_mcp_oauth_fresh`` a grant does, under its cross-process lock.
        """
        if is_mcp_key(key):
            from local_operator.mcp.auth import ensure_mcp_oauth_fresh
            from local_operator.mcp.config import MCPHttpServerConfig

            url = mcp_url_from_key(key)
            return await ensure_mcp_oauth_fresh(
                url, MCPHttpServerConfig(url=url), self._auth_store_instance()
            )
        # FORCED, because a report is the authoritative rejection the owner's clock
        # cannot see: the provider refused a bearer whose ``expires`` is still in
        # the future, and the non-forced probe declined to POST for exactly that
        # reason. ``force`` skips only the expiry pre-check — the store keeps its
        # refresh single-flight and its tombstoned-grant refusal — and the
        # per-credential report window above is what bounds how often a peer can
        # reach this line. It is the owner refreshing its OWN row; the borrower
        # gains no refresh authority. ``_or_raise`` keeps the failure's class so the
        # reply can tell a dead grant from a transport fault.
        return await self._auth_store_instance().ensure_oauth_fresh_or_raise(
            credential_id, force=True
        )

    # -- placement ----------------------------------------------------------

    def placement_frame(self, link: Any, frame: dict[str, Any]) -> dict[str, Any]:
        """Push or pull the placement document on ONE op, ``kind: placement``.

        A ``document`` in the frame is merged INTO THE FILE under its lock
        (``placement.merge_from_peer``), attributed to the device the TRANSPORT
        authenticated — a push that names another device in ``from_device`` is
        refused before the merge (F1), and ``merge`` itself refuses anything that
        claims to come from this device. ``want: "pull"`` answers with THIS device's
        document as it is on disk now. The pull direction is what makes a share
        reach a running peer without a proactive fan-out the relay would have to
        own, and it costs one bounded round trip on a path that was about to refuse
        anyway.
        """
        by, refused = self._caller(link, frame, "", "the placement document")
        if refused is not None:
            return refused
        document = frame.get("document")
        if isinstance(document, dict):
            with suppress(OSError):
                placement_mod.merge_from_peer(
                    self.network_id,
                    document,
                    from_device=by,
                    self_device=self.self_device,
                    root=self.root,
                )
        if str(frame.get("want") or "") != "pull":
            return {"kind": "ack", "key": ""}
        document = self._document().published()
        # THE CONDITIONAL PULL (`wire.CREDENTIAL_PLACEMENT_DIGEST_V1`). The asker names the
        # digest of the rows it already holds FROM THIS DEVICE; when our own rows hash to
        # that same value the merge it would run changes nothing, so the answer is a
        # status instead of a 1.3-1.4 KB document. It hides nothing: the digest is over
        # rows the asker may pull in full, and any difference — a new share, a holder
        # added or removed, a ``doc_rev`` bump — moves it and gets the whole document.
        # The ``_caller`` gate above is unchanged, so this is not a cheaper
        # authorisation, only a cheaper answer to the same question.
        mine = placement_mod.owner_rows_digest(document, self.self_device)
        asked = frame.get("if_digest")
        if isinstance(asked, str) and asked and asked == mine:
            return {"kind": "placement", "unchanged": True, "digest": mine}
        # THE DIGEST IS *NOT* ON THE FULL ANSWER (review round 1, M2). An asker that
        # received a document recomputes the digest from its own merged copy, so this
        # field had no reader — and it would be ~80 B on EVERY full answer, including
        # every answer to a peer that predates the capability (100 % of a mixed fleet),
        # in the very message this PR exists to shrink. An unused field a later build
        # could start trusting is worse than no field.
        return {"kind": "placement", "document": document.to_json()}

    # -- refresh delegation (mesh-refresh-delegation.md §3.2/§3.3) ----------

    def mint_refresh_delegation(
        self,
        *,
        key: str,
        device: str,
        not_after: float,
        exclusivity_confirmed: bool,
        login_epoch: int | None = None,
        max_refreshes: int | None = None,
    ) -> dict[str, Any]:
        """Sign a delegation for ``device`` over ``key`` and record it here.

        THE OPERATOR'S OWN ACT, and the only place a delegation can begin. Each
        refusal is load-bearing:

        * ``exclusivity_confirmed`` — the mint-time gate of §3.5. A login that may
          also be held by an external tool (Claude Code, Codex) cannot be
          delegated, because the first evidence of the clash would be an
          ``invalid_grant`` AFTER a token had been presented. Unknown is refused
          rather than defaulted: a caller that forgets must not be able to
          authorise a refresh nobody can reason about.
        * a second live record — one delegation per ``(owner, key)``, which is the
          owner-side half of "exactly one authorised refresher" (§3.2).
        * a device-bound provider — refused by name through the placement
          document's own helper (§7: Kimi's device fingerprint makes a copy
          meaningless and dangerous).

        The statement is signed through the same operator-key prompt as every
        other operator-signed surface (``operator.sign``), so a human is present
        at the moment authority is created. §6 item 3 — whether a paired node can
        read an operator anchor — is NOT assumed here: the node's certificate is
        looked up in the anchor, and a node that is not in it is REFUSED rather
        than delegated to on faith.
        """
        from local_operator.network.credentials import refresh as refresh_mod
        from local_operator.network.credentials.placement import refuse_device_bound
        from local_operator.network.types import MeshRefusal

        if not exclusivity_confirmed:
            raise MeshRefusal(
                "interactive_required",
                f"delegating {key!r} needs the operator to confirm this login is not used "
                "on another device or by an external tool; without that confirmation the "
                "first clash would surface as a revoked token family, so nothing was "
                "delegated",
            )
        entry = self._entry(key)
        if entry is None or entry.owner_device != self.self_device:
            raise MeshRefusal(
                "not_owner",
                f"{self.self_device_name or self.self_device} does not hold {key!r}",
            )
        refuse_device_bound(key, entry.provider)
        if not device or device == self.self_device:
            raise MeshRefusal("bad_request", "a delegation must name ANOTHER device")
        row_id = self._credential_id_for(key)
        if row_id is None:
            raise MeshRefusal(
                "no_local_credential",
                f"this device has no stored login for {key!r}; sign in here first",
            )
        store = self._auth_store_instance()
        live = store.refresh_delegate_for(row_id)
        if live is not None:
            raise MeshRefusal(
                "already_delegated",
                f"{key!r} is already delegated to {live.get('device') or 'another device'} "
                f"until {_stamp(live.get('not_after'))}; revoke it before delegating to "
                "another device",
            )
        row = store.get_credential(row_id)
        data = dict(getattr(row, "data", {}) or {})
        issued_at = int(time.time())
        epoch = int(login_epoch if login_epoch is not None else 0)
        if max_refreshes is None:
            max_refreshes = refresh_mod.max_refreshes_for(float(not_after) - issued_at)
        statement = self._sign_refresh_statement(
            network_id=self.network_id,
            owner_device=self.self_device,
            owner_spki_fp=self._operator_key_id(),
            node_device=device,
            node_spki_fp=self._node_key_id(device),
            key=key,
            provider=str(entry.provider or key),
            credential_kind="oauth",
            login_incarnation=str(data.get("login_incarnation") or ""),
            family_epoch_at_issue=epoch,
            grant_id=f"rd_{secrets.token_hex(8)}",
            issued_at=issued_at,
            not_after=int(not_after),
            max_refreshes=int(max_refreshes),
            exclusive_holder=True,
            relay_deny=False,
        )
        record = {
            "device": device,
            "grant_id": statement.grant.grant_id,
            "epoch": epoch,
            "issued_at": issued_at,
            "not_after": not_after,
            "statement": statement.statement,
            "state": "active",
            # The login lineage the handback is compared against (§3.3 Rule B).
            "login_incarnation": str(data.get("login_incarnation") or ""),
            "max_refreshes": int(max_refreshes),
        }
        if not store.set_refresh_delegate(row_id, record):
            raise MeshRefusal(
                "internal", f"the delegation for {key!r} could not be recorded; nothing was lent"
            )
        self._audit(
            "credential.refresh_delegated",
            credential_key=key,
            act=self.self_device,
            sub=device,
            grant_id=statement.grant.grant_id,
            epoch=epoch,
        )
        return {
            "ok": True,
            "key": key,
            "device": device,
            "grant_id": statement.grant.grant_id,
            "statement": record["statement"],
            "epoch": epoch,
            "not_after": float(not_after),
            "max_refreshes": int(max_refreshes),
        }

    def refresh_take(self, link: Any, frame: dict[str, Any]) -> dict[str, Any]:
        """Hand the delegated material to the ONE node the record names.

        This is leg 2's second half (§3.7a): the node asks, the owner answers with
        the refresh token, the current bearer, and the statement that authorises
        it. The answer travels inside the encrypted record the transport already
        provides, and the material appears NOWHERE in the audit log — the event
        carries ids only.

        The authority is the RECORD, not the frame: a frame may name any key it
        likes, and the record's ``device`` is the only device this handler will
        serve. A delegation that is not live answers ``not_a_holder`` with the
        shipped sentence, so an old node learns nothing new.
        """
        key = str(frame.get("key") or "")
        by, refused = self._caller(link, frame, key, key)
        if refused is not None:
            return refused
        entry = self._entry(key)
        if entry is None or entry.owner_device != self.self_device:
            return self._refuse(
                link,
                key,
                str(frame.get("provider") or key),
                by,
                "not_owner",
                f"{self.self_device_name or self.self_device} does not hold this login",
            )
        store = self._auth_store_instance()
        row_id = self._credential_id_for(key)
        record = store.refresh_delegate_for(row_id) if row_id is not None else None
        if row_id is None or record is None:
            return self._refuse(
                link,
                key,
                entry.provider or key,
                by,
                "not_a_holder",
                f"{self.self_device_name or self.self_device} holds no live refresh "
                f"delegation for {entry.provider or key!r}",
            )
        if str(record.get("device") or "") != by:
            # Not a refusal about the login: it is delegated to someone else, and
            # naming that device is what lets the operator see the real state.
            return self._refuse(
                link,
                key,
                entry.provider or key,
                by,
                "not_authorised",
                f"{key!r} is delegated to another device until "
                f"{_stamp(record.get('not_after'))}",
            )
        row = store.get_credential(row_id)
        data = dict(getattr(row, "data", {}) or {})
        token = store._presented_refresh_token(data)
        if not token:
            return self._refuse(
                link,
                key,
                entry.provider or key,
                by,
                "grant_invalid",
                f"the login for {entry.provider or key!r} holds no refresh token to delegate",
            )
        self._audit(
            "credential.refresh_taken",
            credential_key=key,
            act=by,
            sub=self.self_device,
            grant_id=str(record.get("grant_id") or ""),
            epoch=int(record.get("epoch") or 0),
        )
        return {
            "kind": "refresh_take",
            "ok": True,
            "key": key,
            "provider": str(entry.provider or key),
            "grant_id": str(record.get("grant_id") or ""),
            "statement": str(record.get("statement") or ""),
            "epoch": int(record.get("epoch") or 0),
            "not_after": float(record.get("not_after") or 0.0),
            "login_incarnation": str(data.get("login_incarnation") or ""),
            "refresh": token,
            "access": data.get("access"),
            "expires": data.get("expires"),
        }

    def refresh_return(self, link: Any, frame: dict[str, Any]) -> dict[str, Any]:
        """The handback's owner half: acknowledge the intent, adopt the last frame.

        ``intent`` (message 1) writes ``state = "recalled"`` and STILL does not
        POST — the family is still on the node, and posting here would be the
        second refresher §3.2 forbids. ``done`` (message 3) adopts the material,
        but only when :func:`refresh.refresh.handback_holds` holds: a higher epoch
        and the same login lineage (§3.3 Rule B). A dropped last frame leaves the
        owner ``family_moved``, which is the honest answer — it serves the bearer
        it still holds, refuses to refresh, and says "sign in again".
        """
        from local_operator.network.credentials import refresh as refresh_mod

        act = str(frame.get("act") or "")
        key = str(frame.get("key") or "")
        by, refused = self._caller(link, frame, key, key)
        if refused is not None:
            return refused
        store = self._auth_store_instance()
        row_id = self._credential_id_for(key)
        # ANY state, deliberately: the handback continues after `recalled`, and a
        # reader that answered only the live record would strand the family on the
        # node at exactly the step the protocol needs to complete.
        record = store.refresh_delegate_record(row_id) if row_id is not None else None
        if row_id is None or record is None or record.get("state") == "failed":
            return self._refuse(
                link,
                key,
                key,
                by,
                "not_a_holder",
                f"no refresh delegation is live for {key!r} on this device",
            )
        if str(record.get("device") or "") != by or str(record.get("grant_id") or "") != str(
            frame.get("grant_id") or ""
        ):
            return self._refuse(
                link,
                key,
                key,
                by,
                "not_authorised",
                "this handback does not name the delegation that is live here",
            )
        epoch = int(frame.get("epoch") or 0)
        if act == "intent":
            # `recalled` STILL DOES NOT POST (§3.3 Rule A, message 2): the family is
            # on the node until the last frame arrives, and refreshing here would
            # be the second refresher the whole fence exists to prevent.
            if not store._update_payload(row_id, _mark_recalled):
                return self._refuse(
                    link,
                    key,
                    key,
                    by,
                    "internal",
                    "the delegation record could not be marked recalled; the handback was "
                    "not acknowledged",
                )
            return {
                "kind": "refresh_return",
                "act": "ack",
                "grant_id": str(record.get("grant_id") or ""),
                "epoch": epoch,
                "ok": True,
            }
        if act != "done":
            return self._refuse(
                link,
                key,
                key,
                by,
                "bad_request",
                f"refresh_return carries act intent|done, not {act!r}",
            )
        incarnation = str(frame.get("login_incarnation") or "")
        if not refresh_mod.handback_holds(
            epoch,
            epoch_at_issue=int(record.get("epoch") or 0),
            incarnation=incarnation,
            login_incarnation=str(record.get("login_incarnation") or ""),
        ):
            # A lower epoch or a superseded family: adopt NOTHING, and say so. The
            # refusal keeps the owner's row as it was, which is the safe direction
            # because its own token is still the one the provider has not seen.
            return self._refuse(
                link,
                key,
                key,
                by,
                "epoch_stale",
                "this handback belongs to an older or superseded login lineage, so it was "
                "not adopted",
            )
        adopted = store.adopt_refresh_handback(
            row_id,
            refresh=frame.get("refresh"),
            access=frame.get("access"),
            expires=frame.get("expires"),
            incarnation=incarnation,
        )
        if not adopted:
            return self._refuse(
                link,
                key,
                key,
                by,
                "internal",
                "the handed-back material could not be adopted; nothing was overwritten",
            )
        self._audit(
            "credential.refresh_returned",
            credential_key=key,
            act=by,
            sub=self.self_device,
            grant_id=str(record.get("grant_id") or ""),
            epoch=epoch,
        )
        return {"kind": "refresh_return", "act": "done", "ok": True, "epoch": epoch}

    def _renewal_frame(self, link: Any, frame: dict[str, Any], kind: str) -> dict[str, Any]:
        """A device-authority ``refresh_take`` / ``refresh_return`` (``renewal.py``)."""
        from local_operator.network.credentials import renewal as renewal_mod

        key = str(frame.get("key") or "")
        by, refused = self._caller(link, frame, key, key)
        if refused is not None:
            return refused
        if kind == "refresh_take":
            answer = renewal_mod.owner_take(self, link, key, by)
            if answer is None:
                return self._refuse(
                    link,
                    key,
                    key,
                    by,
                    "renewal_not_lent",
                    "this login is delegated under an operator-signed statement; it is not "
                    "lent automatically",
                    reason="authority_signed",
                )
            return answer
        if str(frame.get("act") or "") != "done":
            return self._refuse(
                link, key, key, by, "bad_request", "a device-authority write-back is one frame"
            )
        return renewal_mod.owner_return(self, link, key, by, frame)

    def revoke_refresh_delegation(self, key: str, *, device: str = "") -> dict[str, Any]:
        """Stop a delegation and mint the DENY statement that carries the stop.

        A deny is the same signed document with ``relay_deny`` set and
        ``not_after`` at the revoke moment (§3.4 Channel 1), because the
        SIGNATURE is the authority and not the sender: any member may relay it,
        it can only ever reduce, and it is accepted wherever the placement merge
        refuses a third-party relay.

        The owner's own record is cleared in the same act, so the owner may serve
        a live bearer and (after the record is gone) refresh again. The node's
        copy is what the deny statement disables; if the statement never arrives,
        expiry is the backstop and the surfaces say so (§9 Q5).
        """
        from local_operator.network.credentials import refresh as refresh_mod
        from local_operator.network.types import MeshRefusal

        store = self._auth_store_instance()
        row_id = self._credential_id_for(key)
        record = store.refresh_delegate_for(row_id) if row_id is not None else None
        if row_id is None or record is None:
            raise MeshRefusal("not_a_holder", f"no refresh delegation is live for {key!r}")
        held = str(record.get("device") or "")
        if device and device != held:
            raise MeshRefusal(
                "not_authorised", f"{key!r} is delegated to {held or 'another device'}"
            )
        now = int(time.time())
        entry = self._entry(key)
        row = store.get_credential(row_id)
        data = dict(getattr(row, "data", {}) or {})
        deny = self._sign_refresh_statement(
            network_id=self.network_id,
            owner_device=self.self_device,
            owner_spki_fp=self._operator_key_id(),
            node_device=held,
            node_spki_fp=self._node_key_id(held),
            key=key,
            provider=str((entry.provider if entry else "") or key),
            credential_kind="oauth",
            login_incarnation=str(data.get("login_incarnation") or ""),
            family_epoch_at_issue=int(record.get("epoch") or 0),
            grant_id=str(record.get("grant_id") or ""),
            issued_at=int(record.get("issued_at") or 0),
            not_after=min(int(record.get("not_after") or 0), int(time.time())),
            max_refreshes=int(record.get("max_refreshes") or 0) or refresh_mod.WORST_CASE_REFRESHES,
            exclusive_holder=True,
            relay_deny=True,
        )
        # A REVOKE IS A FAMILY-MOVED EVENT (R1-1 ruling). The node held the family;
        # this device must not present the copy it froze at mint, and cannot know
        # whether the node rotated it. The marker, not a bare record removal, is
        # what makes that state visible to every surface without a live attempt.
        store.mark_family_moved(row_id)
        self._audit(
            "credential.refresh_revoked",
            credential_key=key,
            act=self.self_device,
            sub=held,
            grant_id=str(record.get("grant_id") or ""),
            epoch=int(record.get("epoch") or 0),
        )
        return {
            "ok": True,
            "key": key,
            "device": held,
            "grant_id": str(record.get("grant_id") or ""),
            "deny": deny.statement,
            "revoked_at": now,
        }

    # -- the signed statement: one signer, one prompt -----------------------

    def _operator_key_id(self) -> str:
        """The operator anchor's key id, or a refusal that names the setup action.

        §6 item 3 is NOT assumed: an anchor this device cannot read means no
        statement can be minted at all, so it refuses here rather than delegating on
        faith to a node whose abilities nobody proved.
        """
        from local_operator.network.types import MeshRefusal
        from local_operator.operator.trust import load_local_anchor
        from local_operator.operator.verify import key_id_for

        try:
            anchor = load_local_anchor(self.root)
        except Exception:  # noqa: BLE001 — an unreadable anchor is no anchor
            anchor = None
        if anchor is None:
            raise MeshRefusal(
                "interactive_required",
                "this device has no operator authority to sign a refresh delegation with; "
                "set up operator authority on it first",
            )
        return key_id_for(anchor.spki)

    def _node_key_id(self, device: str) -> str:
        """The node's OPERATOR-CERTIFIED key id, from this device's anchor.

        Not the mesh member's Ed25519 key: a delegation is authority over a
        provider login, so it binds the key the operator certified. A device the
        anchor does not certify is refused — the design's §6 item 3 says nothing
        proves a paired node can verify an anchor, and delegating to one would
        assume exactly that.
        """
        from local_operator.network.types import MeshRefusal
        from local_operator.operator.trust import load_local_anchor
        from local_operator.operator.verify import key_id_for

        try:
            anchor = load_local_anchor(self.root)
        except Exception:  # noqa: BLE001
            anchor = None
        if anchor is None:
            raise MeshRefusal(
                "interactive_required",
                "this device has no operator authority, so no delegation can be signed",
            )
        for row in getattr(anchor, "devices", ()) or ():
            if not isinstance(row, dict) or str(row.get("device_id") or "") != device:
                continue
            raw = bytes.fromhex(row["spki_hex"]) if isinstance(row.get("spki_hex"), str) else None
            if raw is None:
                try:
                    from local_operator.operator.verify import _unb64

                    raw = _unb64(str(row.get("spki") or ""))
                except Exception:  # noqa: BLE001
                    raw = None
            if raw:
                return key_id_for(raw)
        raise MeshRefusal(
            "interactive_required",
            f"{device} has no operator-certified key this device knows about, so a "
            "refresh delegation to it could not be verified there; nothing was delegated",
        )

    def _sign_refresh_statement(self, **fields: Any) -> Any:
        """Sign one delegation statement with the operator key. Prompts.

        Returns an object carrying ``statement`` (the encoded document) and the
        fields it was built from, so the caller never re-derives what it signed.
        """
        from local_operator.network.types import MeshRefusal
        from local_operator.operator.verify import REFRESH_GRANT_FIELDS, RefreshGrant

        grant = RefreshGrant(**{name: fields[name] for name in REFRESH_GRANT_FIELDS})
        message = grant.payload()
        signature = self._statement_signature(message)
        if not signature:
            raise MeshRefusal(
                "interactive_required",
                "the delegation was not signed: no operator gesture was given, so nothing "
                "was delegated",
            )
        return _SignedStatement(grant=grant, statement=grant.encode(signature=signature))

    def _statement_signature(self, message: bytes) -> bytes:
        """The operator signature over ``message``, or ``b""``.

        One seam so a test can sign with a fixture key without a prompt, and so the
        production path has exactly one spelling: ``load_signer`` +
        ``sign_message``, the same pair ``team_bridge.hold_release.sign_release``
        uses.
        """
        if self._refresh_signer is not None:
            return self._refresh_signer(message)
        try:
            from local_operator.operator.sign import (
                load_signer,
                resolve_backend_name,
                sign_message,
            )

            root = self.root or Path()
            signer = load_signer(config_root=root, backend_name=resolve_backend_name(root))
        except Exception:  # noqa: BLE001 — no key, or the OS refused the gesture
            return b""
        if signer is None:
            return b""
        try:
            signed = sign_message(signer, message, timeout=None)
        except Exception:  # noqa: BLE001
            return b""
        finally:
            signer.close()
        try:
            return bytes.fromhex(signed.sig)
        except ValueError:
            return b""

    # -- lifecycle (metadata only) -------------------------------------------

    def _lifecycle_gate(
        self, link: Any, frame: dict[str, Any], required: tuple[str, ...]
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any] | None]:
        """``(caller, entries, refusal)`` shared by ``lifecycle_read`` and ``lifecycle_ack``.

        WHO is asking is the link's authenticated device (``_caller``), never the
        frame; a frame naming a different ``recipient_device`` is refused rather than
        served, because a recipient may read only its OWN snapshot. The frame is
        re-validated here (``wire`` already did on decode) so a broker driven
        directly, or by a future transport, cannot skip the metadata-only bounds.
        Every key must be one this device OWNS, exactly as ``grant`` decides it.
        """
        from local_operator.network.credentials import lifecycle as lifecycle_mod
        from local_operator.network.credentials.types import validate_lifecycle_frame

        by, refused = self._caller(link, frame, "", "lifecycle metadata")
        if refused is not None:
            return by, [], refused
        try:
            validate_lifecycle_frame(frame)
            entries = lifecycle_mod.parse_entries(frame, required=required)
        except ValueError as exc:
            return by, [], BrokerError(code="malformed_frame", message=str(exc)).to_detail()
        named = frame.get("recipient_device")
        if named not in (None, "", by):
            return (
                by,
                [],
                self._refuse(
                    link,
                    "",
                    "lifecycle metadata",
                    by,
                    "identity_mismatch",
                    "a recipient may read and acknowledge only its own lifecycle metadata",
                ),
            )
        for item in entries:
            key = item["credential_key"]
            if is_device_bound_provider(key):
                # Like ``grant``: the device-bound answer does not depend on placement
                # (and placement refuses to declare such a key at all).
                continue
            entry = self._entry(key)
            if entry is None or entry.owner_device != self.self_device:
                return (
                    by,
                    [],
                    self._refuse(
                        link,
                        key,
                        key,
                        by,
                        "not_owner",
                        f"{self.self_device_name or self.self_device} does not hold {key!r}; "
                        "ask the device that signed in to it",
                    ),
                )
        return by, entries, None

    def lifecycle_read(self, link: Any, frame: dict[str, Any]) -> dict[str, Any]:
        """Answer the caller's OWN per-key lifecycle snapshot. Reads, never mutates.

        ORDER IS THE POINT: ``consent.check_borrow`` runs FIRST for each key, so the
        finite-journal fence and a sticky deny are inherited from the one place that
        decides them and answer ``withdrawn`` before any counter, candidate list or
        provider state is read. This handler re-decides nothing about consent. A
        state is never a grant: ``available`` says the owner natively holds the login
        and this recipient is covered; the material still comes only through
        ``grant``. Keys the caller is not covered for read as ``absent`` — the same
        answer as a key that does not exist, so existence is not disclosed.
        """
        from local_operator.network.credentials import consent
        from local_operator.network.credentials import lifecycle as lifecycle_mod
        from local_operator.network.credentials.types import validate_lifecycle_frame
        from local_operator.network.types import MeshRefusal

        by, entries, refusal = self._lifecycle_gate(link, frame, ())
        if refusal is not None:
            return refusal
        store_ = lifecycle_mod.LifecycleStore(self.network_id, self.root)
        out: list[dict[str, Any]] = []
        candidates: set[str] | None = None
        for item in entries:
            key, scope = item["credential_key"], item["account_scope_ref"]
            row: dict[str, Any] = {"credential_key": key, "account_scope_ref": scope}
            try:
                consent.check_borrow(self.network_id, self.self_device, by, key, root=self.root)
            except MeshRefusal:
                # Any refusal here (deny, fence, unreadable consent) fails CLOSED.
                row["state"] = lifecycle_mod.STATE_WITHDRAWN
                out.append(row)
                continue
            entry = self._entry(key)
            if is_device_bound_provider(key) or (
                entry is not None and is_device_bound_provider(entry.provider)
            ):
                row["state"] = lifecycle_mod.STATE_NON_PORTABLE
                out.append(row)
                continue
            if candidates is None:
                candidates = self._lifecycle_candidates()
                if candidates is None:
                    return BrokerError(
                        code="unavailable",
                        message="the owner's credential store could not be read; "
                        "nothing was reported",
                    ).to_detail()
            covered, state = self._lifecycle_covered(entry, by, key)
            if state is not None:
                row["state"] = state
            elif not covered or key not in candidates:
                row["state"] = lifecycle_mod.STATE_ABSENT
            else:
                try:
                    known = store_.scopes_for(key)
                    counters = store_.snapshot(key, scope)
                except MeshRefusal as exc:
                    return BrokerError(code=exc.code, message=str(exc)).to_detail()
                if counters is None:
                    # Counters exist for this key under OTHER scopes only: the
                    # requested scope is unresolved, which refuses to infer.
                    row["state"] = (
                        lifecycle_mod.STATE_SCOPE_UNKNOWN if known else lifecycle_mod.STATE_ABSENT
                    )
                else:
                    row["state"] = counters.state
                    row["material_generation"] = counters.material_generation
                    row["login_chain_revision"] = counters.login_chain_revision
            out.append(row)
        reply = {
            "kind": "lifecycle_snapshot",
            "owner_device": self.self_device,
            "recipient_device": by,
            "entries": out,
        }
        try:
            validate_lifecycle_frame(reply)
        except ValueError as exc:  # pragma: no cover — a construction bug, never a peer's
            return BrokerError(code="internal", message=str(exc)).to_detail()
        return reply

    def lifecycle_ack(self, link: Any, frame: dict[str, Any]) -> dict[str, Any]:
        """Receive a recipient's "metadata applied" ack. It proves NOTHING about auth.

        Audited keyless and answered; no state is derived from it (an ack neither
        grants, clears a deny nor raises a counter) and nothing is persisted yet —
        the owner-side ack ledger is a later slice. ``check_borrow`` still runs
        first so a withdrawn recipient is told so, not thanked.
        """
        from local_operator.network.credentials import consent
        from local_operator.network.types import MeshRefusal

        by, entries, refusal = self._lifecycle_gate(
            link, frame, ("material_generation", "login_chain_revision")
        )
        if refusal is not None:
            return refusal
        for item in entries:
            key = item["credential_key"]
            try:
                consent.check_borrow(self.network_id, self.self_device, by, key, root=self.root)
            except MeshRefusal as exc:
                return self._refuse(link, key, key, by, exc.code, str(exc))
        for item in entries:
            self._audit(
                "credential.lifecycle_acked",
                actor=by,
                subject=self.self_device,
                detail={
                    "credential_key": item["credential_key"],
                    "material_generation": item["material_generation"],
                    "login_chain_revision": item["login_chain_revision"],
                },
            )
        return {"kind": "ack", "entries": len(entries)}

    def _lifecycle_candidates(self) -> set[str] | None:
        """Keys this device natively holds, or ``None`` when the store cannot be read."""
        from local_operator.network.credentials import offers
        from local_operator.paths import config_dir

        try:
            rows = offers.enumerate_candidates(
                self.root if self.root is not None else config_dir(), network_id=self.network_id
            )
        except offers.OfferEnumerationError:
            return None
        return {str(row["key"]) for row in rows}

    def _lifecycle_covered(
        self, entry: CredentialPlacementEntry | None, by: str, key: str
    ) -> tuple[bool, str | None]:
        """``(covered, state)``: a placement holder OR a verified permission covers ``key``.

        ``state`` is set only for ``scope_unknown`` — a permission whose required
        account scope the owner cannot confirm. That is reported, never granted.
        """
        from local_operator.network.credentials import consent
        from local_operator.network.credentials import lifecycle as lifecycle_mod
        from local_operator.network.types import MeshRefusal

        if entry is not None and entry.is_holder(by):
            return True, None
        try:
            consent.verified_permission(self.network_id, self.self_device, by, key, {}, self.root)
        except MeshRefusal as exc:
            if exc.code == "scope_unknown":
                return False, lifecycle_mod.STATE_SCOPE_UNKNOWN
            return False, None
        return True, None

    # -- helpers ------------------------------------------------------------

    def _caller(
        self, link: Any, frame: dict[str, Any], key: str, label: str
    ) -> tuple[str, dict[str, Any] | None]:
        """``(device, refusal)``: WHO is asking, from the transport, never the frame.

        ``link.device_id`` is the device whose key the handshake verified; the
        frame's ``from_device`` is only what the sender wrote. It is kept as an
        ASSERTION — an honest client always sends its own id, so a mismatch is a
        forgery or a build bug and is refused as ``identity_mismatch`` with nothing
        lent or changed. A link with no device id at all is refused the same way:
        there is no caller to authorise.
        """
        authenticated = str(getattr(link, "device_id", "") or "")
        claimed = str(frame.get("from_device") or "")
        if not authenticated:
            return "", self._refuse(
                link,
                key,
                label,
                claimed,
                "identity_mismatch",
                "this request arrived on a link with no authenticated device; nothing was "
                "lent or changed",
            )
        if claimed and claimed != authenticated:
            return authenticated, self._refuse(
                link,
                key,
                label,
                authenticated,
                "identity_mismatch",
                f"this request named {claimed} as its sender but arrived from "
                f"{authenticated}; nothing was lent or changed",
            )
        return authenticated, None

    def _document(self) -> PlacementDocument:
        """The sharing list AS IT IS ON DISK NOW. Read per request, never cached (F2).

        One small JSON read per broker request. A cached copy is what let a revoke
        made by the CLI — another process — go unnoticed until the relay restarted.
        """
        return PlacementDocument.load(self.network_id, self.root, self_device=self.self_device)

    def _entry(self, key: str) -> CredentialPlacementEntry | None:
        return self._document().entry(key)

    def _mcp_row_id(self, url: str) -> int | None:
        """The owner's ``mcp-oauth`` ROW id for ``url``, the same row ``McpTokenStorage``
        reads (matched on ``identity_key == url``), or ``None``."""
        from local_operator.mcp.auth import MCP_OAUTH_PROVIDER

        try:
            rows = self._auth_store_instance().list_credentials(MCP_OAUTH_PROVIDER)
        except Exception:  # noqa: BLE001 — an unreadable store holds nothing to lend
            return None
        for row in rows:
            if row.identity_key == url:
                return int(row.id)
        return None

    def _auth_store_instance(self) -> Any:
        """The owner's own ``AuthStore``, built on first use.

        Built with ``config_dir=root``, EXACTLY as ``session_factory`` builds the
        one a session uses: the broker must read the same ``auth.db`` the operator's
        sessions do, and a second store with its own path would hold its own locks —
        the cross-process lease is the defence, and two leases over two files
        enforce nothing.
        """
        if self._auth_store is None:
            with self._auth_store_lock:
                if self._auth_store is None:
                    if self._auth_store_closed:
                        raise _BrokerLoopClosed("the credential broker is closed")
                    from local_operator.providers.auth_store import AuthStore

                    store = AuthStore(config_dir=self.root)
                    # The owner relay renews its own logins to serve grants: a LENT one is
                    # claimed from the renewing node first, exactly as in a session
                    # (mesh-credential-renewal §B.3 R3). Without the fence a lent row is
                    # refused by the store (fail closed).
                    from local_operator.network.credentials.renewal import (
                        OwnerLendFence,
                    )

                    store.set_lend_fence(OwnerLendFence(self.root))
                    self._auth_store = store
                    self._owns_auth_store = True
        return self._auth_store

    def _selection_policy(self) -> str:
        """The owner's effective ``retry.accountSelectionPolicy`` for a lend.

        Resolved by ``effective_account_selection_policy`` — the function a local
        session's settings go through, legacy ``usageAwareAccountPick`` included —
        from the owner's own config root. A missing or unreadable config is the
        shipped default, which is what the lend ran under before this was read.
        """
        from local_operator.network import store as net_store
        from local_operator.providers.account_policy import (
            DEFAULT_ACCOUNT_SELECTION_POLICY,
            effective_account_selection_policy,
        )

        try:
            retry = net_store.read_config(("retry",), {}, self.root)
        except Exception:  # noqa: BLE001 — a config read must not fail a lend
            logger.debug("lend: could not read the selection policy", exc_info=True)
            return DEFAULT_ACCOUNT_SELECTION_POLICY
        return effective_account_selection_policy({"retry": retry})

    def _credential_id_for(self, key: str, reported_id: int = 0) -> int | None:
        """The owner's row id for ``key``, for the report arms. Prefers the lent row.

        THE REPORT'S TARGET MUST BE THE ROW THAT WAS LENT (audit Q5 #4): on a
        multi-row owner, resolving a peer's report to the provider's FIRST row made a
        quota block — or a provoked refresh — land on a login the borrower never
        touched. A report naming the granted ``credential_ref.credential_id`` is
        believed only when that id exists in the id space the arms can act on — this
        device's own rows for the entry's provider — because the id is a peer's
        claim. A name this device cannot match is NOT actioned (the arms answer
        ``noted``) rather than redirected to a row the peer never mentioned; an
        ABSENT field keeps the first-row pick exactly as it was, which is what an
        older peer's frame carries.

        MCP rows are matched by the server URL, which is their identity: one row per
        URL, and the id a peer saw is only a spelling of that same row, so the
        reported id adds nothing there and is ignored.
        """
        if is_mcp_key(key):
            return self._mcp_row_id(mcp_url_from_key(key))
        entry = self._entry(key)
        if entry is None:
            return None
        try:
            rows = self._auth_store_instance().list_credentials(entry.provider)
        except Exception:  # noqa: BLE001
            return None
        ids = [int(row.id) for row in rows]
        if reported_id:
            return reported_id if reported_id in ids else None
        return ids[0] if ids else None

    def _quota_eligibility(
        self, provider: str, model_id: str, excluded_ids: tuple[int, ...] = ()
    ) -> QuotaEligibility | None:
        """The store's quota eligibility for ``provider``, or ``None`` when unreadable.

        The producer ``quota_blocked`` never had (audit Q5 #9), read only when the
        owner's own cascade came back EMPTY. The judgement — which rows a live block
        or spent usage keeps out, and when the earliest one is PROVEN to reopen — is
        ``AuthStore.quota_eligibility``'s, made from the same evidence the selection
        applies; this only asks. An unreadable store explains nothing, and the caller
        keeps ``no_local_credential``.
        """
        try:
            return self._auth_store_instance().quota_eligibility(
                provider, model_id, exclude_credential_ids=excluded_ids
            )
        except Exception:  # noqa: BLE001 — an unreadable store explains nothing
            return None

    def _account_denied_rows(
        self, by: str, key: str, provider: str
    ) -> tuple[frozenset[int], frozenset[int]]:
        """``(row ids whose account by is denied, every native OAuth row id)``.

        Metadata only: read from the store's credential-free inventory (no token is
        decrypted to decide what to hide), matched on the same ``account_id`` the
        mint guard compares. An unreadable store or consent document hides nothing:
        this only narrows a lend, and the mint guard still refuses a denied account.

        ROWS ARE MATCHED ON THE PROVIDER THEY ARE STORED UNDER (#3437 review R1-1,
        QA Q-2), the id the resolve itself selects from: ``provider`` is the owner's
        ``entry.provider``, and a login flavour stores under its base id
        (``credential_provider_id``). Matching the placement KEY instead hid nothing
        for an aliased key, and the session-hashed split came straight back.

        The account is compared as TEXT (R1-3): ``json_extract`` returns a numeric
        ``account_id`` as an ``int``, which never equals a ``str`` ref.
        """
        from local_operator.network.credentials import consent

        accounts = consent.denied_accounts(self.network_id, self.self_device, by, key, self.root)
        if not accounts:
            return frozenset(), frozenset()
        from local_operator.providers.auth_store import AuthStore
        from local_operator.providers.registry import credential_provider_id

        # THE SAME DATABASE the resolve reads (``_auth_store_instance``), not a
        # path re-derived from ``root``: an injected store or an ambient default
        # would otherwise be inventoried from a different file than it selects from.
        db_path = getattr(self._auth_store_instance(), "_db_path", None)
        snapshot = AuthStore.native_oauth_inventory(Path(db_path)) if db_path else None
        stored = credential_provider_id(provider)
        oauth: set[int] = set()
        denied: set[int] = set()
        for row_provider, row_id, _marker, account, _email, _org, _origin, ctype in snapshot or ():
            if credential_provider_id(str(row_provider)) != stored or ctype != "oauth":
                continue
            oauth.add(int(row_id))
            if account is not None and str(account) in accounts:
                denied.add(int(row_id))
        return frozenset(denied), frozenset(oauth)

    def _row_stamps(self, provider: str) -> dict[int, int]:
        """``{credential_id: updated_at}`` for a provider, to observe a refresh.

        The store stamps ``updated_at`` on every write, so a refresh is visible as a
        moved stamp on the row that served the grant. Read BEFORE and AFTER the
        resolve, which is what makes ``refreshed`` on the wire an observation rather
        than a guess.
        """
        try:
            rows = self._auth_store_instance().list_credentials(provider)
        except Exception:  # noqa: BLE001
            return {}
        return {int(row.id): int(row.updated_at or 0) for row in rows}

    def _classify_refresh_failure(
        self, exc: BaseException, key: str, *, by: str = "", for_session: str = ""
    ) -> BrokerError:
        """Turn the store's failure classes into the design's refusal codes.

        The distinction the codes exist for: ``grant_invalid`` means the IdP has
        refused the grant and only a re-login helps (the tombstone, written by the
        store's own path), while ``refresh_failed`` is a transient outage that a
        retry can fix. Collapsing them is how an operator is told to sign in again
        for a network blip.

        ``grant_invalid`` ALSO RECORDS THE REPAIR (owner-relogin design §3.5, gap 2).
        It used to reach the borrower only: no ``credential.report`` row, so the
        derivation behind ``lop network doctor`` and the inbox item could not see
        a dead provider login even in principle. ``by``/``for_session`` name the
        borrower the refusal is for; ``refresh_failed`` writes nothing, because a
        retry can still fix it.
        """
        from local_operator.providers.auth_store import CredentialInvalidError

        # ``Any`` because the dict is unpacked with ``**``: typed as ``dict[str, str]``
        # pyright reads every key as a ``str``, including ``retry_after_ms``, and
        # reports the explicit int argument as a conflict. The same spelling this
        # package's CLI already uses for its ``**fields``.
        common: dict[str, Any] = {
            "key": key,
            "owner_device": self.self_device,
            "owner_device_name": self.self_device_name,
        }
        if isinstance(exc, CredentialInvalidError):
            self._record_reauth_required(key, by, for_session=for_session)
            return BrokerError(code="grant_invalid", message=str(exc), **common)
        return BrokerError(
            code="refresh_failed",
            retry_after_ms=30_000,
            message=f"{exc.__class__.__name__}",
            **common,
        )

    def _is_admin(self, device: str) -> bool:
        """Whether ``device`` holds the ``admin`` ROLE in this network.

        Read from the member record rather than from a capability: the design's
        capability vocabulary has no ``trust``/``admin`` member, and role is the
        thing an admin invite grants.

        A POOL MEMBER IS NEVER AN ADMIN, whatever its stored role says (code review
        round 1, MAJOR 1). What this gate authorises is device-bound credential work
        — a forced refresh handing out the operator's own logins — and a pool member
        borrows session-scoped grants for its own lifetime. Admission clamps such a
        row's role to ``drive``, so the ``kind`` test is the belt for a row written
        another way.
        """
        if not device:
            return False
        if device == self.self_device:
            return True
        try:
            from local_operator.network import store

            for record in store.list_networks(self.root):
                member = record.member(device)
                if member is not None:
                    return str(member.role) == "admin" and str(member.kind) != "pool"
        except Exception:  # noqa: BLE001
            return False
        return False

    def _refuse(
        self,
        link: Any,
        key: str,
        provider: str,
        by: str,
        code: str,
        message: str,
        *,
        retry_after_ms: int = 0,
        reason: str = "",
        for_session: str = "",
    ) -> dict[str, Any]:
        """One refusal, audited on the owner and shaped as §3.2's failure reply.

        ``for_session`` is optional audit attribution. Callers outside ``grant()``
        leave it empty, preserving their existing audit rows (``AuditEvent`` omits
        an empty ``session_id``).
        """
        error = BrokerError(
            code=code,
            key=key,
            owner_device=self.self_device,
            owner_device_name=self.self_device_name,
            retry_after_ms=retry_after_ms,
            message="",
            reason=reason,
        )
        # The peer gets the CODE and the owner's own words; the SENTENCE the operator
        # reads is rendered where the operator is (``client.py`` →
        # ``messages.py``), because only that side knows the last-seen time and
        # whether the operator can run the remedy locally.
        detail: dict[str, Any] = {
            "credential_key": key,
            "act": self.self_device,
            "sub": by,
            "code": code,
            "capability": "broker_credential",
        }
        if error.reason in BROKER_ERROR_REASONS:
            # WHICH ARM REFUSED (#3066 follow-up, QA r2 Q7). ``quota_blocked`` alone
            # reads the same for "the holder excluded every login it saw resting" and
            # "this device's own pool is spent"; the marker the wire reply already
            # carries tells them apart. Only the quota-arm vocabulary is recorded (a
            # fixed word, never an id, label or value), so every other refusal's
            # audit row is byte-for-byte what it was.
            detail["reason"] = error.reason
        self._audit(
            "credential.grant_refused",
            actor=self.self_device,
            subject=by,
            session_id=for_session,
            detail=detail,
        )
        error.message = message or f"{provider!r} was refused ({code})"
        return error.to_detail()

    def _audit(self, event: str, **fields: Any) -> None:
        """One audit record, best effort. The token is never a parameter."""
        if self.audit is None:
            return
        try:
            from local_operator.network.audit import AuditEvent

            self.audit.record(
                AuditEvent(
                    event=event,
                    network_id=self.network_id,
                    epoch=self._epoch(),
                    actor_name=self.self_device_name,
                    actor_kind="device",
                    **fields,
                )
            )
        except Exception:  # noqa: BLE001 — a log that cannot be written is not a refusal
            pass

    def _epoch(self) -> int | None:
        try:
            from local_operator.network import store

            return int(store.load(self.network_id, self.root).epoch)
        except Exception:  # noqa: BLE001
            return None

    def close(self, *, timeout: float = BROKER_LOOP_STOP_TIMEOUT_S) -> None:
        """Stop the broker's loop; joined, bounded and reported by ``_BrokerLoop``.

        This method used to schedule ``loop.stop()`` and return, so a caller could
        not tell a wedged loop from a clean stop. The join-and-report lives in
        :meth:`_BrokerLoop.close` so the relay's teardown and a direct call share
        one implementation; its closed latch makes a second call a no-op (and stops
        a late request restarting the loop).
        """
        self._github_source.close(timeout=timeout)
        if self._github_lender is not None:
            self._github_lender.close()
        self._loop.close(timeout=timeout)
        # Only close a self-created AuthStore once the broker's event-loop
        # thread has actually stopped: closing SQLite under a wedged survivor
        # thread would turn its hang into a ProgrammingError mid-statement, and
        # caller-injected stores belong to the caller. Latching
        # ``_auth_store_closed`` prevents an uninitialised closed broker from
        # opening a fresh leaking AuthStore on a late request.
        loop_stopped = self._loop.is_stopped()
        with self._auth_store_lock:
            self._auth_store_closed = True
            store = self._auth_store if (self._owns_auth_store and loop_stopped) else None
            if store is not None:
                self._owns_auth_store = False
        if store is not None:
            try:
                store.close()
            except Exception:  # noqa: BLE001 — teardown must not raise on a broken store
                logger.debug("mesh broker: auth store close failed", exc_info=True)


#: The private attribute a relay server carries its one broker under.
#:
#: A STASH ON THE SERVER, not a side table: a ``WeakKeyDictionary`` cannot key
#: every object a caller hands in (a test's ``SimpleNamespace`` is not weakly
#: referenceable, and the per-relay keeper is part of the tested behaviour), and
#: an ``id()``-keyed table can alias after a freed server's id is reused — a
#: stale broker served for a different relay. The server object IS the identity;
#: the broker lives on it and dies with it. Built under a lock because the
#: relay's peer handler and the ``credential_revoke`` local op can race for the
#: first build on two different threads.
_BROKER_ATTR = "_mesh_credential_broker"
_BROKER_LOCK = threading.Lock()


def _lifecycle_unsupported(kind: Any) -> dict[str, Any]:
    """An unserved ``lifecycle_*`` kind, answered BY NAME and never as ``internal``.

    ``internal`` reads as an owner build fault; a newer peer's kind is not one.
    """
    return BrokerError(
        code="unsupported",
        message=f"this build does not serve {kind!r}; nothing was read or changed",
    ).to_detail()


def _caused_by_invalid_grant(exc: BaseException | None) -> bool:
    """Whether the IdP's own ``invalid_grant`` sits anywhere in ``exc``'s chain.

    The store re-raises the provider's :class:`InvalidGrantError` as
    ``CredentialInvalidError`` (chained ``from``), and also raises that class for
    refusals it makes on its own rules; only the first is an IdP verdict (#3560
    review M2). The import is local because ``callback_server`` is a heavy module
    this one otherwise never needs. Bounded by a seen-set: a chain can cycle.
    """
    if exc is None:
        return False
    from local_operator.providers.oauth.callback_server import InvalidGrantError

    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, InvalidGrantError):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def invalidate_github_source_on_panic(server: Any, network_id: str) -> None:
    """Evict memory synchronously; never wait for remote token DELETE or auth.db.

    The trust fence already holds. Read only the existing, matching broker so
    panic neither starts a broker nor evicts an unrelated network's login cache.
    """
    broker = getattr(server, _BROKER_ATTR, None)
    if broker is not None and (not network_id or broker.network_id == network_id):
        source = getattr(broker, "_github_source", None)
        if source is not None:  # An older/custom broker has no raw cache to evict.
            source.invalidate()


def revoke_lent_on_panic(server: Any, network_id: str) -> int:
    """Revoke every token this relay lent in ``network_id`` because a panic latched.

    Called by BOTH panic paths on the relay (raised: ``_ctl_panic``; received:
    ``_op_panic``) after the trust write. It reads the EXISTING broker only and
    never builds one: a relay that never brokered has minted nothing, and building
    a broker (and its loop) inside an incident path would add work, not safety.
    A broker for another network is left alone — the panic is per network. Never
    raises: the panic's own latch and broadcast must not depend on GitHub answering.
    """
    # FIRST, and with no broker or network guard: ending an operation a device could simply
    # start again is safe, and one that keeps running through an incident is not.
    forge_dispatch.kill_jobs(server, cause="panic")
    # THE RENEWAL LENDS END TOO (#3955 Q1), broker or not: the lent record lives in
    # auth.db, and a relay restarted since the lend has no broker yet.
    _end_renewal_lends(server, network_id, devices=None, cause="panic")
    broker = getattr(server, _BROKER_ATTR, None)
    # An EMPTY ``network_id`` revokes this relay's broker network on purpose: an
    # incident whose scope is unknown fails closed (revoke), never open. Only a
    # NAMED other network is left alone. Review #3920 n2.
    if broker is None or (network_id and broker.network_id != network_id):
        return 0
    try:
        return broker.revoke_all_outstanding(cause="panic")
    except Exception:  # noqa: BLE001 — the latch already holds; tokens still expire
        logger.warning("panic: revoking lent GitHub tokens failed", exc_info=True)
        return 0


def revoke_lent_on_removal(server: Any, network_id: str, device_ids: Iterable[str]) -> int:
    """DELETE the GitHub tokens this relay lent to devices that just left ``network_id``.

    WHY (review #3947 M2): before the offline hold the lender's scheduled DELETE
    fired at the 15-minute grant window, which bounded a removed node's App token to
    15 min. Since 2026-11-14 it fires at the hold end — for the App arm the token's
    own hour — and the borrower-side DELETE on membership loss needs the removed node
    to cooperate, which a lost or stolen node (the reason one is removed) will not.
    So the owner revokes here, like panic's owner half (:func:`revoke_lent_on_panic`).

    Called by the relay after ``member rm`` (raised), after a peer's rotation that
    names removed devices (received) and after a ``leave``. Reads the EXISTING
    broker only (a relay that never brokered minted nothing), leaves another
    network's broker alone, and never raises: the removal is already committed.
    A PAT has no revoke endpoint; this only reaches App tokens.
    """
    from local_operator.network.credentials import github as github_app

    device_ids = [str(device) for device in device_ids if device]
    # First, like the panic's: the renewal store below can be slow.
    for device_id in device_ids:
        forge_dispatch.kill_jobs(server, device_id=device_id, cause="member_removed")
    # A removed or departed node's renewal lend ends here as well (#3955 Q1).
    _end_renewal_lends(server, network_id, devices=device_ids, cause="member_removed")
    broker = getattr(server, _BROKER_ATTR, None)
    if broker is None or (network_id and broker.network_id != network_id):
        return 0
    revoked = 0
    for device_id in sorted(set(device_ids)):
        try:
            revoked += broker.revoke_outstanding(
                github_app.GITHUB_KEY, device_id, cause="member_removed"
            )
        except Exception:  # noqa: BLE001 — the tombstone holds; the token's hour bounds it
            logger.warning("member removal: revoking lent GitHub tokens failed", exc_info=True)
    return revoked


def lent_token_tracked(server: Any, network_id: str, key: str, holder: str) -> bool:
    """Whether :func:`revoke_lent_on_removal` will DELETE ``holder``'s ``key`` token.

    The same broker lookup and network guard as that function, and the same key
    (``GITHUB_KEY``) it revokes, so the receipt's "revocation requested" count
    cannot claim a DELETE the removal will not attempt (G9 review R1-1).
    """
    broker = getattr(server, _BROKER_ATTR, None)
    if broker is None or (network_id and broker.network_id != network_id):
        return False
    if key != github_app.GITHUB_KEY:
        return False
    return broker.tracks_lent_token(key, holder)


def _end_renewal_lends(
    server: Any, network_id: str, *, devices: list[str] | None, cause: str
) -> None:
    """``renewal.end_lends`` on the relay's root and audit log. Never raises."""
    try:
        from local_operator.network.credentials import renewal as renewal_mod

        renewal_mod.end_lends(
            getattr(server, "root", None),
            network_id,
            devices=devices,
            cause=cause,
            audit=getattr(server, "audit", None),
        )
    except Exception:  # noqa: BLE001 — the incident already committed
        logger.warning("ending renewal lends failed (%s)", cause, exc_info=True)


def broker_for_relay(server: Any) -> MeshCredentialBroker | None:
    """The broker for ``server``, built on first need and kept — or ``None``.

    ONE accessor for BOTH callers (the ``net_broker`` peer handler and the
    ``credential_revoke`` local op) because there must be exactly one broker per
    relay: the revoke op must reach the same in-memory mint registry the peer
    handler mints into, and a second broker object would revoke nothing.
    ``None`` is deliberately NOT cached — a share that arrives after the relay
    started must be served without a restart (``for_relay``'s docstring).
    """
    with _BROKER_LOCK:
        # THE CHECK SHARES THE LOCK WITH THE STOP HOOK, and that is the whole fix
        # (review round 1, R1-1). Read outside it, an accessor that passed just
        # before ``_stop`` was set still built and stashed after the hook's stash
        # read — a loop started behind the reaper, on a relay that cannot restart.
        # Holding the same lock makes the two orders the only two: the accessor
        # builds first (the hook then closes it), or the hook runs first and this
        # check refuses. Python's lock is not reentrant, so ``stop_broker_for_relay``
        # takes it for its read and closes outside it.
        stop = getattr(server, "_stop", None)
        if stop is not None and stop.is_set():
            # The by-name refusal a device that owns nothing already gets; the
            # handler's caller answers it honestly instead of starting a loop.
            return None
        broker = getattr(server, _BROKER_ATTR, None)
        if broker is not None:
            return broker
        broker = MeshCredentialBroker.for_relay(server)
        if broker is not None:
            try:
                setattr(server, _BROKER_ATTR, broker)
            except Exception:  # noqa: BLE001 — a server that refuses attributes
                # keeps no keeper; it pays a rebuild per request rather than
                # growing a module-level table that outlives it.
                pass
        return broker


def stop_broker_for_relay(server: Any, *, timeout: float = BROKER_LOOP_STOP_TIMEOUT_S) -> None:
    """Close the broker this relay created, if it created one (slice ``on_stop``).

    THE STASH IS READ, NOT ``broker_for_relay``: that accessor builds on first
    need, and a relay that never brokered anything has no loop to stop — creating
    one during teardown would be the exact leak this hook exists to prevent.

    THE STASH IS KEPT after the close. The server is what the broker belongs to,
    and the closed broker is the object a late request must reach (its loop
    refuses to restart) rather than a fresh one built behind the stop. The server
    dies with the relay; nothing module-level retains it.
    """
    with _BROKER_LOCK:
        # SAME LOCK AS THE ACCESSOR (R1-1): a build that passed its ``_stop`` check
        # cannot land between this read and the close. The close runs OUTSIDE the
        # lock because it joins a thread, and holding the build lock across a join
        # would serialise every late request behind a wedged loop.
        broker = getattr(server, _BROKER_ATTR, None)
    if broker is None:
        return
    broker.close(timeout=timeout)


def _already_expired(expiry: float | None, *, now: float | None = None) -> bool:
    """Whether a stored token's own recorded expiry is in the past.

    ``None`` means "no opinion" (no row, no token, or a server that quoted no
    lifetime) and must NEVER read as expired: forcing a re-authorisation on a
    provider that issues non-expiring tokens is the failure
    ``McpTokenStorage.stored_token_expiry`` documents at its own definition.
    """
    if expiry is None:
        return False
    return float(expiry) <= (now if now is not None else time.time())


def remote_block_scope(claimed: str, model_id: str) -> str:
    """The ``model:<family>`` scope a peer's quota report may write, or ``""``.

    ``""`` means "this report cannot be scoped faithfully", and the caller then
    writes NOTHING rather than an account-wide block. Only a family this device's
    own registry parses out of a known model is accepted, because the block READ
    (``AuthStore.is_blocked_for_model``) matches by substring: a slug like ``a`` or
    ``""`` would stop every model on the account, which is the over-block a scoped
    report exists to avoid. The borrower's own scope (``configure._write_quota_block``
    writes ``model:fable``) wins when it is one of those families; otherwise the
    family is derived from the model the borrower ran, as ``rotate_sibling`` does.
    """
    families = _known_model_families()
    if claimed:
        slug = claimed.removeprefix("model:") if claimed.startswith("model:") else ""
        return f"model:{slug}" if slug in families else ""
    if not model_id:
        return ""
    from local_operator.model.registry import model_family

    family = model_family(model_id)
    return f"model:{family}" if family in families else ""


def _known_model_families() -> frozenset[str]:
    """Every non-empty family the shipped registry's Anthropic models parse to."""
    from local_operator.model.registry import anthropic_models, model_family

    return frozenset(filter(None, (model_family(model_id) for model_id in anthropic_models)))


def _broker_deadline_s() -> float:
    """The registered owner-side deadline for ``net_broker``, or a safe default."""
    try:
        from local_operator.network.credentials import BROKER_OP_DEADLINE_S

        return float(BROKER_OP_DEADLINE_S)
    except Exception:  # noqa: BLE001
        return 75.0


def _grant_ttl_s(root: Path | None) -> float:
    """``network.credentials.grant_ttl_s`` through the package's ONE config reader."""
    from local_operator.network.credentials import grant_ttl_s

    return float(grant_ttl_s(root))


def _offline_hold_until_ms(
    root: Path | None, now_ms: int, token_exp_ms: int, grant_exp_ms: int
) -> int:
    """The owner's stated offline hold: ``min(token expiry, now + offline_hold_s)``.

    WHY THE OWNER STATES IT: only the owner knows the token's real expiry, and only
    the owner's operator approved how long its logins may be used unasked (C5,
    2026-11-13). Never below ``grant_exp_ms``, so a stated hold can only extend
    the pre-existing ``held_offline`` window, never shrink it. ``token_exp_ms = 0``
    (a static key, a PAT) has no known end, so the hold alone bounds it.
    """
    from local_operator.network.credentials import offline_hold_s

    ceiling = now_ms + int(offline_hold_s(root) * 1000)
    hold = min(token_exp_ms, ceiling) if token_exp_ms else ceiling
    return max(hold, grant_exp_ms)


def _token_arm_narrowing(root: Path | None, repositories: Sequence[str]) -> dict[str, Any]:
    """Deliver the resolved list without losing explicit-clear ordering semantics."""
    from local_operator.network.credentials import github as github_app

    github_app.owner_designation(root)
    return github_app.grant_narrowing(repositories, explicit=True)


def _app_arm_narrowing(root: Path | None, repositories: Any) -> dict[str, Any]:
    """The App arm's delivery: the list this mint was narrowed to, always explicit.

    Also marks the owner as having lent a designation, so a later clear on this
    owner reaches token-arm borrowers too if the source ladder moves off the App.
    """
    from local_operator.network.credentials import github as github_app

    # Only a hand-picked designation creates the legacy clear marker. Marking
    # an enumerated default would misread its next unset config as a clear and
    # disable automatic lending immediately after its first successful serve.
    github_app.owner_designation(root)
    return github_app.grant_narrowing(repositories, explicit=True)
