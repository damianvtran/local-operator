"""Bounded browser-login host for the desktop's authenticated control plane.

Provider flows own OAuth state, PKCE, callbacks and credential persistence. This
host only relays public progress and supplies an ephemeral paste rendezvous; no
access/refresh token or submitted key is ever part of an operation snapshot.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable
from urllib.parse import urlsplit

from local_operator.harness.types import AbortSignal
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.oauth.callback_server import (
    LoginCallbacks,
    LoginDeniedError,
    LoginTimeoutError,
)
from local_operator.providers.registry import (
    ProviderDefinition,
    get_provider_definition,
)

if TYPE_CHECKING:
    # Imported where a controller is built, not at module scope:
    # ``providers.controller`` pulls the httpx client stack, and this module is
    # on ``lop serve``'s import path through ``routes.auth``, so every server
    # boot paid for an HTTP client that only a provider login or logout uses
    # (backend load report B-F10).
    from local_operator.config import ConfigManager
    from local_operator.providers.controller import ProviderController

logger = logging.getLogger(__name__)

LOGIN_TIMEOUT_S = 900
MAX_OPERATIONS = 32

#: How long ``POST /v1/auth/login`` waits for a flow to publish something the
#: renderer can act on (its URL, its prompt, or a terminal state) before replying.
#:
#: WHY the route waits at all: the flow runs as a task, and the route used to
#: snapshot the operation the instant it was scheduled -- before the task had run
#: one step -- so the first reply was ALWAYS ``state=starting, auth_url=null``.
#: The renderer opens the browser only when that first reply carries a URL, so no
#: browser opened until the user pressed "reopen" (the reported "sign-in doesn't
#: pop up until I click again"). A URL is ready within milliseconds on a working
#: machine: it needs a loopback bind, PKCE, and for a device flow one HTTP round
#: trip. The bound is for the slow case, and it is SHORT because it holds an HTTP
#: request open: past it the route replies anyway and the renderer's poll picks
#: the URL up, which is the old behaviour rather than a failure.
LOGIN_READY_TIMEOUT_S = 3.0

#: How long cancelling a sign-in waits for its flow to finish tearing down.
#:
#: WHY a bound: ``start`` holds its lock across the cancel of the operation it
#: supersedes (so the old flow's loopback port is free before the new one binds),
#: which makes teardown time ADDITIVE -- every queued start waits out the one
#: ahead of it. A real flow tears down in ~50 ms (it closes a loopback server),
#: but nothing in a provider flow promises that, and an unbounded wait meant one
#: teardown that never returned wedged every later sign-in AND ``close`` (review
#: round 2, MINOR 2). Past the bound the old task keeps unwinding on its own and
#: the op already reads ``cancelled``; the new flow's bind ladder then pokes
#: ``/cancel`` at a port it still holds and retries, which is the path a stale
#: sibling login always took.
CANCEL_TEARDOWN_TIMEOUT_S = 2.0

#: The message for a sign-in whose browser path is primary and whose paste prompt
#: is only a fallback (Anthropic, Z.AI). It leads with the browser, because that
#: is what almost everyone does; the old copy led with "Paste the key...", which
#: sent users looking for a key that their flow never asks for.
OPTIONAL_PASTE_MESSAGE = (
    "Finish signing in in your browser. If it shows a code instead of returning "
    "here, paste that code."
)


class SignInUnavailableError(RuntimeError):
    """A start refused because the host is shutting down.

    Its own class, not a ``ValueError``, because the route maps ``ValueError`` to
    422 ("your request was invalid") and this request was fine -- the server is
    going away, which is 503 (review round 3, NIT 2). The renderer shows the
    message either way; the status is what a client classifies on.
    """


@dataclass
class LoginOperation:
    id: str
    provider: str
    state: str = "starting"
    message: str = "Starting sign-in."
    auth_url: str | None = None
    instructions: str | None = None
    created_at: float = field(default_factory=time.monotonic)
    task: asyncio.Task[None] | None = field(default=None, repr=False)
    pending_input: asyncio.Future[str | None] | None = field(default=None, repr=False)
    prompt_id: str | None = None
    #: A device flow's code, published as a field so the renderer need not parse
    #: it back out of ``instructions`` ("Enter code: ABCD-1234").
    user_code: str | None = None
    #: The short loopback ``/launch`` alias a callback flow serves beside its
    #: full authorization URL.
    launch_url: str | None = None
    #: True when the open paste prompt is a FALLBACK beside a browser flow that
    #: is still the primary path (``paste_code_flow`` without a required paste).
    #: Fixed per provider at start, so it is also true before the prompt opens;
    #: cleared once the browser/paste race has been decided, because any prompt
    #: a provider opens AFTER that (Vertex asking for a project ID) is required.
    input_optional: bool = False
    #: Set when the fallback paste prompt was answered or cancelled, i.e. the
    #: callback race is over; cleared by ``on_input_rejected`` because a
    #: rejected paste is re-offered as the SAME optional fallback.
    paste_race_over: bool = field(default=False, repr=False)
    #: Last ``on_progress`` narration: a post-auth prompt's question.
    last_progress: str | None = field(default=None, repr=False)
    #: What the successful sign-in wrote to config (``defaults_applied`` in the
    #: snapshot), filled BEFORE ``state`` becomes ``succeeded`` so a poller that
    #: sees success sees it too.
    defaults_applied: dict[str, Any] | None = None
    #: The monotonic time the FLOW itself gives up, which is what ``expires_in``
    #: counts down to. Starts at this host's own cap and is replaced by the
    #: flow's real deadline when the flow reports one: a callback flow times out
    #: at 300 s and a device code lives as long as the provider says, so counting
    #: down 900 s told the user they had ten minutes after the flow had expired.
    deadline: float = field(default_factory=lambda: time.monotonic() + LOGIN_TIMEOUT_S)
    #: Set once the operation has something for the renderer to act on (a URL, a
    #: prompt) or has ended; ``POST /v1/auth/login`` waits on it before replying.
    ready: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    #: Aborted by ``cancel``: the op is ABANDONED from that moment, whether or not
    #: its task has finished unwinding. One flag with two readers: this host's
    #: own writes (callbacks, terminal state, login defaults) stand down on it,
    #: and ``ProviderController.login`` -- which does the credential write this
    #: host cannot reach -- refuses to store a result once it is aborted. Without
    #: it a flow that outlived the teardown bound could still finish: flip
    #: ``cancelled`` back to ``succeeded``, store its credential and rewrite
    #: ``config.yml`` for a provider the user had abandoned, possibly after the
    #: newer sign-in set its own defaults (review round 3, MINOR 2).
    signal: AbortSignal = field(default_factory=AbortSignal, repr=False)
    #: Additive recovery copy, never provider/controller text. Only a successful
    #: Radient operation publishes it; routing inventories remain unchanged.
    retained_notice: str | None = None
    #: What this operation acts on beyond the provider, never published: the
    #: AWS profile of a Bedrock SSO sign-in, so a second sign-in for the SAME
    #: profile is refused (409) while other providers' flows are untouched.
    subject: str | None = field(default=None, repr=False)

    @property
    def abandoned(self) -> bool:
        return self.signal.aborted

    def snapshot(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "provider": self.provider,
            "state": self.state,
            "message": self.message,
            "retained_notice": (
                self.retained_notice
                if self.state == "succeeded" and self.provider == "radient"
                else None
            ),
            "auth_url": self.auth_url,
            "launch_url": self.launch_url,
            "user_code": self.user_code,
            "instructions": self.instructions,
            "input_required": self.pending_input is not None and not self.pending_input.done(),
            "input_optional": self.input_optional,
            "prompt_id": self.prompt_id,
            "expires_in": max(0, int(self.deadline - time.monotonic())),
            "defaults_applied": self.defaults_applied,
        }


def apply_desktop_login_defaults(
    manager: ConfigManager | None, provider_id: str, *, oauth: bool
) -> dict[str, Any] | None:
    """Apply the shared login-defaults policy after a desktop sign-in or key save.

    The desktop is the third front end on ``providers.login_defaults`` (after the
    CLI's ``login`` and the TUI's ``/login``). Before this it applied no policy
    at all, so a first-run user who signed in from Settings was left with an
    empty hosting and no model -- the one surface built for first-time setup was
    the one that did not set anything up. The POLICY is not restated here: this
    only reads the config, calls the planner, writes through the shared
    ``apply_login_defaults``, and shapes the result for the wire.

    Returns ``defaults_applied``:
    ``{"hosting", "model", "model_name", "receipt"}``, or ``None`` when an
    existing working choice was left alone (nothing written, nothing to say).
    ``hosting`` is the hosting now in effect when something was written, and
    ``None`` when nothing was -- the decision-only case, which still carries a
    receipt explaining why. ``model_name`` is the display name ("Claude Opus
    5.5"), so the renderer can say what was chosen without a second lookup.

    The LIVE-SESSION repair is deliberately not here: it is ``desktop_rehome``'s
    job, runs later (it awaits every owner), and folds its count into this
    receipt as the additive ``rehomed_sessions`` field. What this function
    supplies to it is the CONFIG half — the default the user ended up with —
    which the planner decides and the re-home then targets.

    ``manager`` is re-read first: the TUI, the CLI and other server routes write
    the same ``config.yml`` through their own managers, and planning against a
    stale in-memory copy -- or writing it back whole -- would decide on, and then
    clobber, a choice made elsewhere since this server booted.

    Never raises: the credential is already stored, and a config write failure
    (read-only dir) must not turn a successful sign-in into a failed one.
    """
    if manager is None:
        return None
    try:
        from local_operator.providers.login_defaults import (
            apply_login_defaults,
            plan_login_defaults,
        )
        from local_operator.providers.model_access import (
            credentialed_chat_providers_here,
        )

        manager.reload()
        hosting = manager.get_config_value("hosting")
        # The accessibility predicate the planner cannot derive itself: which
        # providers have a credential on THIS machine right now. Computed AFTER
        # the credential write (the caller stores first), so the provider the
        # user just signed in to is in the set, and computed through the
        # one-shot helper rather than a shared controller because this function
        # runs on a WORKER thread (``asyncio.to_thread`` at both call sites) and
        # a store read belongs to the thread that opened it. ``None`` (unreadable
        # store) disables only the stranded-default repair — every other case is
        # unaffected.
        try:
            accessible = credentialed_chat_providers_here(
                config_dir=Path(manager.config_dir),
                config_values=manager.get_config().values,
            )
        except Exception:  # noqa: BLE001 — the repair degrades, the login does not
            logger.debug("could not read credential access for %s", provider_id, exc_info=True)
            accessible = None
        plan = plan_login_defaults(
            provider_id,
            hosting,
            manager.get_config_value("model_name"),
            oauth=oauth,
            accessible=accessible,
            config_dir=manager.config_dir,
        )
        wrote = apply_login_defaults(manager, plan)
        if plan.receipt is None:
            return None
        return {
            "hosting": (plan.hosting or hosting or None) if wrote else None,
            "model": plan.model_name or None,
            "model_name": plan.model_label,
            "receipt": plan.receipt,
        }
    except Exception:  # noqa: BLE001 - never fail a completed sign-in
        logger.warning("could not apply login defaults for %s", provider_id, exc_info=True)
        return None


class DesktopAuth:
    def __init__(
        self,
        store: AuthStore,
        config_dir: Any = None,
        config_manager: ConfigManager | None = None,
    ):
        self.store = store
        # The config ROOT ``ProviderController`` resolves its store-first
        # readers under. It used to be a ``CredentialManager``, deleted in PR2b;
        # ``Any`` keeps this module free of a config import and ``None`` means
        # the HOME-derived default.
        self.config_dir = config_dir
        #: The server's own manager, which a successful sign-in writes its
        #: defaults through. ``None`` (a host built without one) skips that step
        #: rather than inventing a second manager on a possibly different root.
        self.config_manager = config_manager
        #: Repairs LIVE sessions the just-stored credential stranded: an async
        #: callable taking the login provider's id and returning
        #: ``(moved, deferred)`` — the ``(old, new)`` label pairs that switched,
        #: and the old labels of the busy conversations the owner refused, which
        #: the receipt counts (see ``server/utils/desktop_rehome``). The provider
        #: id is what the first-login rule is evaluated against, so it is passed
        #: per call rather than frozen in. Installed by the routes host
        #: (``get_desktop_auth``), which is the only place that can reach the
        #: app's session pool; ``None`` — every direct construction, tests
        #: included — means "this host has no sessions to repair", and the
        #: sign-in still applies the config defaults exactly as before. Set as an
        #: attribute rather than a constructor argument so the pool's lazy
        #: construction (it is built by the first request that needs it) cannot
        #: be frozen into a stale ``None`` here.
        self.rehome: (
            "Callable[[str], Awaitable[tuple[list[tuple[str, str]], list[str]]]] | None"
        ) = None
        self.operations: dict[str, LoginOperation] = {}
        # Serialises ``start``'s cancel-then-create. Superseding AWAITS the old
        # flow's teardown (so its loopback port is free before the new flow
        # binds), and that await is a yield point: without the lock, two starts
        # that interleave (a double-click, two windows, a retry fired inside the
        # route's ready wait) both cancel the same old op and both create a flow
        # -- two live flows on one fixed port, the exact state ``start`` exists
        # to prevent. ``close`` takes it too, so a shutdown cannot interleave a
        # start and leave an operation running past ``store.close()``.
        #
        # One per event loop (see ``_lock``): an ``asyncio.Lock`` binds to the
        # loop of its first CONTENDED use and raises on any other, so one built
        # here would break a host driven from a second loop. Weakly keyed so a
        # finished loop (a test's) takes its lock with it.
        self._start_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
            weakref.WeakKeyDictionary()
        )
        #: Set by ``close``; a start queued behind it must not create a flow on
        #: a store that is already closed.
        self._closed = False
        #: Flows whose teardown outlived ``CANCEL_TEARDOWN_TIMEOUT_S``. Held so
        #: the still-unwinding task is not garbage-collected mid-teardown once
        #: its operation is evicted from ``operations``.
        self._lingering: set[asyncio.Task[None]] = set()

    def _lock(self) -> asyncio.Lock:
        """The start/close lock for the RUNNING loop.

        Production has one loop per app, so this is one lock. The guard is for a
        host exercised from a second loop (a test reusing an app, a second
        client), where a lock bound to the first loop would raise on contention
        (review round 2, NIT 4). Mutual exclusion across loops is meaningless --
        a task on one loop cannot await a lock owned by another -- so each loop
        gets its own.

        A lock PER loop, never one replaceable slot: with a slot, a call from
        loop B swapped the lock out while a task on loop A still held the old
        one, and the next start on loop A took the fresh, unheld lock and ran
        alongside the holder -- two supersedes at once on one loop, the state
        the lock exists to prevent (review round 3, MINOR 1).
        """
        loop = asyncio.get_running_loop()
        lock = self._start_locks.get(loop)
        if lock is None:
            lock = self._start_locks[loop] = asyncio.Lock()
        return lock

    def controller(self) -> ProviderController:
        from local_operator.providers.controller import ProviderController

        return ProviderController(self.store, self.config_dir)

    async def start(self, provider: str) -> LoginOperation:
        definition = get_provider_definition(provider)
        if definition is None or definition.login is None:
            raise ValueError("This provider has no browser sign-in flow.")
        # ONE active operation, still: several providers share one fixed loopback
        # port, and two live flows could race a rotating credential grant. What
        # changed is who wins. A second start used to be REFUSED (409 "A sign-in
        # is already active") -- but the operation holding the slot was almost
        # always one the user had already abandoned (closed the panel, switched
        # provider, or pressed retry after a browser that never opened), so the
        # refusal blocked exactly the retry that was the way out, for up to the
        # flow's 300 s timeout. The newest request is the user's current intent,
        # so it SUPERSEDES the old one, for any provider: the old flow is
        # cancelled (its loopback server is stopped by its own ``finally`` before
        # the new flow binds) and reads ``cancelled`` / "Replaced by a new
        # sign-in." to anyone still polling it. Nothing depended on the 409: the
        # renderer surfaced it as an error string and offered no other path.
        async with self._lock():
            if self._closed:
                # A start queued behind ``close``: its store is gone.
                raise SignInUnavailableError("Sign-in is unavailable while the server shuts down.")
            # A flow already cancelled and left unwinding past the bound
            # (``_lingering``) is not re-cancelled: it reads ``cancelled``
            # already, and waiting on it again would charge every later start
            # the full bound for a flow nobody can stop.
            for active in [
                op
                for op in self.operations.values()
                if op.task and not op.task.done() and op.task not in self._lingering
            ]:
                await self.cancel(active)
                active.message = "Replaced by a new sign-in."
            while len(self.operations) >= MAX_OPERATIONS:
                del self.operations[next(iter(self.operations))]
            op = LoginOperation(
                id=str(uuid.uuid4()),
                provider=definition.id,
                input_optional=definition.paste_code_flow and not definition.paste_prompt_required,
            )
            self.operations[op.id] = op
            # Created INSIDE the lock, so the next start (queued on it) sees this
            # task as the active op and supersedes it rather than racing it.
            op.task = asyncio.create_task(self._run(op, definition))
            return op

    async def _run(self, op: LoginOperation, definition: ProviderDefinition) -> None:
        # Every write below is guarded on ``op.abandoned``: once ``cancel`` has
        # run, the op's public state is ``cancelled`` and owned by ``cancel``, and
        # a flow still unwinding past the bound must not repaint it (a late
        # ``on_auth_url`` set ``waiting`` + a URL the renderer read as a live
        # sign-in) or finish it.
        def settle(state: str, message: str) -> None:
            if not op.abandoned:
                op.state, op.message = state, message

        def on_url(url: str, instructions: str | None = None) -> None:
            if op.abandoned:
                return
            parsed = urlsplit(url)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username
                or (
                    parsed.scheme == "http"
                    and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
                )
            ):
                raise ValueError("The provider returned an invalid sign-in URL.")
            op.auth_url = url
            op.instructions = instructions
            op.state = "waiting"
            op.message = "Complete sign-in in your browser."
            op.ready.set()

        def on_flow_details(
            *,
            user_code: str | None = None,
            launch_url: str | None = None,
            expires_in: float | None = None,
        ) -> None:
            if op.abandoned:
                return
            # The launch alias is only ever a loopback URL (``_launch_url``), but
            # it is checked like the auth URL anyway: it reaches a browser opener.
            if launch_url:
                parsed = urlsplit(launch_url)
                if parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1"}:
                    op.launch_url = launch_url
            op.user_code = user_code[:64] if user_code else None
            if expires_in and expires_in > 0:
                op.deadline = min(time.monotonic() + float(expires_in), op.deadline)

        def on_progress(message: str) -> None:
            # Narration the provider controls (not upstream HTTP bodies, which
            # go through on_warning/errors), surfaced so a post-auth prompt shows
            # its actual question. Bounded so a long line cannot bloat polling.
            if op.abandoned or not message:
                return
            text = str(message).strip()[:240]
            op.last_progress = text
            op.message = text

        def on_input_rejected() -> None:
            op.paste_race_over = False

        def on_warning(_message: str) -> None:
            # Provider errors can include HTTP bodies or a rejected paste.
            # Relay an actionable state, never those uncontrolled strings.
            if not op.abandoned:
                op.message = "Sign-in could not use that response. Check it and try again."

        async def on_setup_input(field: str, default: str, secret: bool) -> str | None:
            # This is a required configuration step after OAuth, not another
            # optional code paste. Publish the explicit field label instead of
            # inferring a question from provider progress narration.
            op.paste_race_over = True
            # Desktop rejects empty /input submissions; its cancel endpoint is
            # the way out. Do not reuse CLI's empty-to-cancel instruction here.
            op.last_progress = field
            return await on_input()

        async def on_input() -> str | None:
            if op.abandoned:
                # No prompt for a flow nobody is watching; None is the paste
                # flows' own "declined", so they end as cancelled.
                return None
            pending = asyncio.get_running_loop().create_future()
            my_prompt_id = str(uuid.uuid4())
            if op.paste_race_over:
                # The fallback prompt already lost or answered the race, so this
                # one is a REQUIRED follow-up after authorization.
                op.input_optional = False
            op.pending_input = pending
            op.prompt_id = my_prompt_id
            if op.input_optional:
                # The browser is still the primary path; the prompt is only the
                # fallback. Staying ``waiting`` keeps the renderer on the browser
                # step, and ``input_required``/``input_optional`` tell it a paste
                # box may sit beside it as a secondary action.
                op.state = "waiting"
                op.message = OPTIONAL_PASTE_MESSAGE
            else:
                op.state = "input_required"
                op.message = (
                    op.last_progress
                    if op.paste_race_over and op.last_progress
                    else "Paste the key or sign-in response requested by this provider."
                )
            op.ready.set()
            try:
                return await pending
            finally:
                # Answered or cancelled, the fallback's race is decided either
                # way (``_await_code`` now awaits the cancelled reader before
                # ``exchange_token``, so this lands before any follow-up prompt).
                op.paste_race_over = True
                # Only clear the prompt THIS call opened: a cancelled earlier
                # prompt unwinding late must never wipe a newer one, which left
                # Desktop answering 409 to a live follow-up question.
                if op.prompt_id == my_prompt_id:
                    op.pending_input = None
                    op.prompt_id = None
                    # Only a PROMPT state goes back to ``waiting``. A flow that
                    # ends (timeout, denied callback, success) cancels this
                    # prompt task without awaiting it, so this ``finally`` can
                    # run AFTER ``_run`` has already written the terminal state
                    # -- and an unconditional reset turned "expired"/"failed"
                    # into a live-looking ``waiting`` the renderer kept polling
                    # (QA round 1, Q1).
                    if op.state == "input_required":
                        op.state = "waiting"

        callbacks = LoginCallbacks(
            on_auth_url=on_url,
            on_progress=on_progress,
            on_warning=on_warning,
            on_input_rejected=on_input_rejected,
            on_manual_code_input=on_input if definition.accepts_paste_prompt else None,
            on_setup_input=on_setup_input if not definition.local_setup else None,
            on_flow_details=on_flow_details,
        )
        from local_operator.providers.controller import ProviderController
        from local_operator.providers.oauth.radient import RadientLoginDisabled

        controller = ProviderController(
            self.store, self.config_dir, login_callbacks=lambda _definition: callbacks
        )
        try:
            async with asyncio.timeout(LOGIN_TIMEOUT_S):
                # ``signal`` is what stops the CREDENTIAL write for an abandoned
                # flow: the controller stores inside this call, out of this
                # host's reach, and refuses once the signal is aborted.
                # Desktop's `/input` route already validates pasted API keys
                # before resolving `on_manual_code_input`, so skip repeating
                # the network check inside `create_api_key_login`.
                await controller.login(
                    definition.id,
                    open_browser=lambda _url: None,
                    signal=op.signal,
                    validate_api_key=False,
                )
            if not op.abandoned:
                # Off the event loop: it reads and writes config.yml.
                applied = await asyncio.to_thread(
                    apply_desktop_login_defaults,
                    self.config_manager,
                    definition.id,
                    oauth=definition.login_kind != "api_key",
                )
                # …and then repair the sessions this credential stranded (see
                # server/utils/desktop_rehome). AFTER the config write, so the new
                # default is what the re-home targets; guarded, because a sign-in
                # that succeeded must not be reported as failed by a repair that
                # could not reach an owner.
                moved: list[tuple[str, str]] = []
                deferred: list[str] = []
                if self.rehome is not None:
                    try:
                        # The LOGIN PROVIDER rides along: the re-home is
                        # first-login-only, and which call this is cannot be
                        # derived from config or the store (operator
                        # refinement, round 1).
                        moved, deferred = await self.rehome(definition.id)
                    except Exception:  # noqa: BLE001 — the sign-in already succeeded
                        logger.warning(
                            "could not re-home sessions after the sign-in to %s",
                            definition.id,
                            exc_info=True,
                        )
                from local_operator.server.utils.desktop_rehome import with_rehome_count

                op.defaults_applied = with_rehome_count(applied, moved, deferred)
            if definition.id == "radient" and not op.abandoned:
                from local_operator.providers.auth_cli import (
                    format_retained_radient_logins,
                )

                # Only fixed local copy + safe row references cross this
                # boundary, never a controller return, grant note or raw error.
                retained = format_retained_radient_logins(self.store.retained_radient_login_ids())
                op.retained_notice = "\n".join(retained) if retained else None
            settle("succeeded", "Sign-in complete.")
        except RadientLoginDisabled:
            # The sign-in verified; only the preserved local disable remains.
            # Reporting that as "failed" contradicted the sentence beside it and
            # invited a retry of a flow that had just worked (design round 2,
            # D1). The state is non-failure, and the message carries the nuance
            # plus the fact that nothing else moved.
            settle(
                "succeeded",
                "Sign-in verified. This Radient sign-in stays disabled; "
                "its saved state was preserved. Nothing else changed.",
            )
        except asyncio.CancelledError:
            settle("cancelled", "Sign-in cancelled.")
        except LoginDeniedError:
            # Browser-side ?error=access_denied (user canceled consent or backed
            # out of inline MFA setup): settle as cancelled with neutral copy
            # rather than generic "Sign-in failed" or claiming MFA setup failed.
            from local_operator.i18n.keys import cli_login
            from local_operator.i18n.messages import render_resolved

            settle("cancelled", render_resolved(cli_login.denied()))
        except (TimeoutError, LoginTimeoutError):
            # ``LoginTimeoutError`` is the FLOW's own timeout (no callback within
            # 300 s, or a device code that expired). It subclasses ``LoginError``,
            # not ``TimeoutError``, so it used to fall through to the generic
            # branch below and read "Sign-in failed. Check the provider" -- the
            # wrong remedy for a user who simply took too long.
            settle("expired", "Sign-in expired. Start again when you are ready.")
        except Exception:
            settle("failed", "Sign-in failed. Check the provider and try again.")
        finally:
            op.auth_url = op.instructions = op.launch_url = op.user_code = None
            op.ready.set()
            controller.close()

    def active_bedrock_sso(self, profile: str) -> LoginOperation | None:
        for op in self.operations.values():
            if (
                op.provider == "bedrock"
                and op.subject == profile
                and op.task is not None
                and not op.task.done()
                and not op.abandoned
            ):
                return op
        return None

    async def start_bedrock_sso(self, profile: str, kind: str) -> LoginOperation:
        """Run ``aws sso login`` / ``aws login`` for one profile as an operation.

        Design §7 route 5: an ordinary ``LoginOperation`` the renderer polls
        with ``GET /v1/auth/operations/{id}`` and cancels with ``DELETE`` —
        both already route through ``cancel`` above, which aborts the op's
        signal, and ``sso_login`` kills the CLI's process group on that abort.

        It does NOT supersede other operations the way ``start`` does: that
        rule exists because browser flows share one fixed loopback port, and
        the AWS CLI binds none of ours. The route refuses a second sign-in for
        the same profile (409) via :meth:`active_bedrock_sso`. Nothing is
        stored by this operation: the CLI writes its own token cache, and the
        connection is saved separately by ``PUT .../bedrock/connection``.
        """
        async with self._lock():
            if self._closed:
                raise SignInUnavailableError("Sign-in is unavailable while the server shuts down.")
            while len(self.operations) >= MAX_OPERATIONS:
                del self.operations[next(iter(self.operations))]
            from local_operator.providers.bedrock.sso_login import SSO_LOGIN_TIMEOUT_S

            op = LoginOperation(
                id=str(uuid.uuid4()),
                provider="bedrock",
                subject=profile,
                deadline=time.monotonic() + SSO_LOGIN_TIMEOUT_S,
            )
            self.operations[op.id] = op
            op.task = asyncio.create_task(self._run_bedrock_sso(op, profile, kind))
            return op

    async def _run_bedrock_sso(self, op: LoginOperation, profile: str, kind: str) -> None:
        from local_operator.i18n.keys import wire_login_bedrock as k
        from local_operator.i18n.messages import render_resolved
        from local_operator.providers.bedrock import sso_login

        def settle(state: str, message: str) -> None:
            if not op.abandoned:
                op.state, op.message = state, message

        def on_url(url: str, instructions: str | None = None) -> None:
            # Only an https URL reaches the renderer's browser opener; the AWS
            # CLI's device URL always is one.
            parsed = urlsplit(url)
            if op.abandoned or parsed.scheme != "https" or not parsed.hostname:
                return
            op.auth_url = url
            op.instructions = instructions
            op.state = "waiting"
            op.message = instructions or op.message
            op.ready.set()

        def on_flow_details(
            *,
            user_code: str | None = None,
            launch_url: str | None = None,
            expires_in: float | None = None,
        ) -> None:
            if not op.abandoned:
                op.user_code = user_code[:64] if user_code else None

        def on_progress(message: str) -> None:
            # ``aws login`` opens the browser itself and reports its URL only
            # as text (``sso_login`` module doc): publish it as the message so
            # the renderer can show it without opening a second tab.
            if op.abandoned:
                return
            op.message = message
            if op.state == "starting":
                op.state = "waiting"
            op.ready.set()

        callbacks = LoginCallbacks(
            on_auth_url=on_url, on_progress=on_progress, on_flow_details=on_flow_details
        )
        from local_operator.providers.bedrock.profiles import login_command

        command = login_command(profile, kind) or ""  # type: ignore[arg-type]
        settle("starting", render_resolved(k.sso_started(profile=profile)))
        try:
            result = await sso_login.run_sso_login(
                profile, kind=kind, callbacks=callbacks, abort=op.signal  # type: ignore[arg-type]
            )
            if result.session.state in ("expired", "missing"):
                settle("failed", render_resolved(k.sso_run_yourself(command=command)))
            else:
                settle("succeeded", render_resolved(k.sso_done(profile=profile)))
        except asyncio.CancelledError:
            settle("cancelled", render_resolved(k.sso_cancelled()))
        except sso_login.SsoLoginFailed as failed:
            if failed.timed_out:
                settle("expired", render_resolved(k.sso_timeout(profile=profile)))
            else:
                settle("failed", render_resolved(k.sso_failed(profile=profile, command=command)))
        except sso_login.SsoLoginRefused as refused:
            # The route pre-checks every refusal; this is the race where `aws`
            # vanished between the check and the spawn.
            settle("failed", render_resolved(k.sso_cli_missing()))
            logger.debug("bedrock sso sign-in refused at spawn: %s", refused.code)
        except Exception:  # noqa: BLE001 - never leak CLI/provider text to the renderer
            logger.debug("bedrock sso sign-in failed", exc_info=True)
            settle("failed", render_resolved(k.sso_failed(profile=profile, command=command)))
        finally:
            op.auth_url = op.instructions = op.launch_url = op.user_code = None
            op.ready.set()

    async def cancel(self, op: LoginOperation) -> None:
        # A second cancel of an op already abandoned returns at once: the first
        # already paid the teardown bound, and a lingering flow cannot be stopped
        # by asking again -- ``DELETE`` on one used to wait the full bound every
        # time (review round 3, MINOR 2).
        if op.abandoned or op.task is None or op.task.done():
            return
        task = op.task
        # Abandon FIRST, then publish the terminal state, then wait: from here on
        # the flow's own writes are no-ops, so ``cancelled`` is final the moment
        # it is written and nothing the flow does later can undo it. Written here
        # rather than left to the task because a cancel before a coroutine's
        # first step skips its ``finally`` entirely.
        op.signal.abort("Sign-in cancelled.")
        op.state, op.message = "cancelled", "Sign-in cancelled."
        op.auth_url = op.instructions = op.launch_url = op.user_code = None
        op.ready.set()
        task.cancel()
        # Bounded: see ``CANCEL_TEARDOWN_TIMEOUT_S``. ``asyncio.wait`` neither
        # raises on the timeout nor cancels again, so a slow teardown simply
        # keeps running unobserved while this caller moves on.
        await asyncio.wait({task}, timeout=CANCEL_TEARDOWN_TIMEOUT_S)
        if not task.done():
            logger.warning(
                "sign-in %s for %s did not finish tearing down within %.1fs",
                op.id,
                op.provider,
                CANCEL_TEARDOWN_TIMEOUT_S,
            )
            self._lingering.add(task)
            task.add_done_callback(self._lingering.discard)

    def idle_update_busy(self) -> bool:
        """A sign-in can still write credentials after its HTTP kickoff returns."""
        return any(not task.done() for task in self._lingering) or any(
            op.task is not None and not op.task.done() for op in self.operations.values()
        )

    async def close(self) -> None:
        # Under the start lock (review round 2, MINOR 3): without it a start
        # could create its op between this iteration and the ``clear()``, and
        # that flow kept running past ``store.close()``. ``_closed`` covers the
        # start already queued on the lock, which runs after this releases it.
        async with self._lock():
            self._closed = True
            # Concurrently, so shutdown costs ONE teardown bound, not one per op.
            await asyncio.gather(*(self.cancel(op) for op in list(self.operations.values())))
            self.operations.clear()
            self.store.close()
