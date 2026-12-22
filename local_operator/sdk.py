"""``local_operator.sdk`` — the typed embedding surface over the session machinery.

WHAT THIS IS. One facade over the machinery the five existing consumers already
drive — ``session_factory.create_session`` (construction), the session runtime's
``engage_runtime`` / ``spawn_owned_session`` (delivery, detached or in-process)
and ``SessionProtocol`` (driving and observation). ``lop exec``, the TUI, the
desktop server, the mobile relay and the benchmark apparatus all sit on that
same machinery; the SDK exists so a *programmatic* caller stops reaching for the
primitives — an ``argparse.Namespace`` here, a hand-built tool list there — and
joins the same path instead. The value is precisely that nothing downstream is
new: caching, compaction, failover, delegation, skills, guides, MCP and
approvals are the session's behaviour, and they arrive through the same objects
they arrive through everywhere else.

THE RULE FOR EDITORS: **``sdk.py`` may adapt shape, never semantics.** Any
behavioural change belongs in ``Session`` / ``harness`` / ``session_factory``,
where every consumer sees it — a change made here would make the SDK a second,
divergent implementation, which is the failure mode the design (and the task
that produced it) exists to prevent. Do not add a loop, a tool dispatcher, a
subagent runner, a provider client, or a place where an ``AgentEvent`` is
re-shaped. The event stream's JSON projection for line-oriented consumers stays
``headless_print.printable_event``; the SDK does not invent a second
serialization.

ISOLATION IS A HARD DEFAULT, NOT A FLAG. Session construction goes through
explicit :class:`~local_operator.session.spec.SessionRoots`; the facade scopes
``LOCAL_OPERATOR_CONFIG_DIR`` / ``LOCAL_OPERATOR_HOME`` to those roots around
construction (and around spawns, whose children inherit the scoped environment
instead of the caller's), asserts the roots the environment actually resolves,
refuses a second, different root while another is live in the process, and
refuses the operator's own uid-default roots (or a store under ``/tmp`` /
``$TMPDIR``) unless the caller opted in explicitly. The cache root is checked
by its real resolver too: it derives from ``$HOME`` independently of the two
overrides, so a run whose ``HOME`` is not redirected is told, loudly, rather
than left looking isolated (the incident class from the design's §4).

IMPORT CONTRACT. This module imports the standard library plus
``local_operator.paths`` and ``local_operator.session.spec`` at module scope.
Every engine import is **function-local** — the same discipline
``exec_mode._make_default_session_factory`` and
``serving.spawn_owned_session`` follow, and for the same reason: touching this
module must not put the composition root on anybody's import graph. The
re-exports below are served by PEP 562 ``__getattr__`` (the pattern
``local_operator/providers/__init__.py`` uses), and ``tests/unit/test_sdk.py``
pins both halves.

WHAT PR 1 IS, AND WHAT IT DEFERS — stated here because the surface is
published additive-stable and the gaps must not be discovered by reading the
code:

* ``open_session`` (own mode) is the full in-process surface: spec → the exec
  helpers (``exec_startup.resolve_startup`` / ``declared_tool_inventory``) →
  ``create_session`` → the post-open attachment sequence → the approval policy.
* ``open_session(mode="attach")`` opens the viewer path for a session whose
  runtime is ALREADY live (``create_session(has_ui=True)``'s
  ``AttachedSession``). A cold id is refused with a remedy; auto-spawning a
  runtime to attach to is deferred.
* ``spawn_session`` / ``deliver`` drive ``engage_runtime`` against the explicit
  root and carry what the spawn contract can carry (``resume``, ``hosting``,
  ``model``, ``birth_effort``, ``notifications``). The post-open selectors
  (``team`` / ``profile`` / ``tools`` / ``name`` / ``goal`` / non-default
  ``approvals`` / ``yolo``) are refused loudly, not ignored: the runtime child
  is composed from its environment, and there is no sanctioned channel for
  them yet. A caller who needs attachments on a detached session composes:
  open in-process, attach, dispose, then ``spawn_session`` on the same id —
  resume restores the attachment sidecars. The single-call sugar awaits the
  benchmark pilot (PR 2), whose needs should pin its shape.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, cast, overload

from local_operator.paths import AGENT_HOME_ENV, CONFIG_DIR_ENV
from local_operator.session.spec import (
    ApprovalPolicy,
    SessionIsolationError,
    SessionRoots,
    SessionSpec,
    SessionSpecError,
    spec_refusal_text,
)

if TYPE_CHECKING:  # the names `__getattr__` serves, for type checkers only
    from contextlib import AbstractAsyncContextManager
    from typing import TextIO

    from local_operator.harness.request_admission import (
        RequestAdmission,
        RequestAdmissionRefused,
    )
    from local_operator.harness.types import AgentEvent, EventHandler
    from local_operator.harness.verifier_evidence import (
        VerifierEvidence,
        VerifierEvidenceItem,
    )
    from local_operator.i18n.messages import Msg
    from local_operator.output_contract import MarkdownSchema, decode_output
    from local_operator.research_evidence import (
        AuxiliaryUsageReceipt,
        PublicResearchPolicy,
    )
    from local_operator.session.protocol import (
        OwningSessionProtocol,
        SessionProtocol,
        ViewerSessionProtocol,
    )
    from local_operator.session.runtime.launch import (
        EngageOutcome,
        Errand,
        PeerMessageErrand,
        PromptErrand,
        SteerErrand,
        WakeErrand,
        WarmErrand,
    )

__all__ = [
    "AgentEvent",
    "ApprovalPolicy",
    "AuxiliaryUsageReceipt",
    "PublicResearchPolicy",
    "auxiliary_usage",
    "raw_public_evidence",
    "EngageOutcome",
    "Errand",
    "EventHandler",
    "MarkdownSchema",
    "PeerMessageErrand",
    "PromptErrand",
    "RequestAdmission",
    "RequestAdmissionRefused",
    "SessionEventStream",
    "SessionIsolationError",
    "SessionOpenRefused",
    "SessionRoots",
    "SessionSpec",
    "SessionSpecError",
    "SteerErrand",
    "ViewerSessionProtocol",
    "VerifierEvidence",
    "VerifierEvidenceItem",
    "WakeErrand",
    "WarmErrand",
    "decode_output",
    "deliver",
    "events",
    "format_event_trace",
    "open_session",
    "spawn_session",
    "trace_events",
    "SessionProtocol",
]

#: Where each deferred re-export lives. Resolved on first access and cached in
#: the module dict, exactly like ``local_operator/providers/__init__.py`` — the
#: engagement vocabulary pulls the runtime package, the event types pull
#: pydantic, and the protocols pull the session API; none of that may be the
#: price of ``import local_operator.sdk``. ``tests/unit/test_sdk.py`` asserts
#: every name here resolves and that ``import local_operator.sdk`` leaves the
#: heavy set absent.
_LAZY_REEXPORTS: dict[str, str] = {
    "AuxiliaryUsageReceipt": "local_operator.research_evidence",
    "PublicResearchPolicy": "local_operator.research_evidence",
    "PromptErrand": "local_operator.session.runtime.launch",
    "SteerErrand": "local_operator.session.runtime.launch",
    "PeerMessageErrand": "local_operator.session.runtime.launch",
    "WakeErrand": "local_operator.session.runtime.launch",
    "WarmErrand": "local_operator.session.runtime.launch",
    "Errand": "local_operator.session.runtime.launch",
    "EngageOutcome": "local_operator.session.runtime.launch",
    "AgentEvent": "local_operator.harness.types",
    "RequestAdmission": "local_operator.harness.request_admission",
    "RequestAdmissionRefused": "local_operator.harness.request_admission",
    "EventHandler": "local_operator.harness.types",
    "MarkdownSchema": "local_operator.output_contract",
    "decode_output": "local_operator.output_contract",
    "SessionProtocol": "local_operator.session.protocol",
    "ViewerSessionProtocol": "local_operator.session.protocol",
    "VerifierEvidence": "local_operator.harness.verifier_evidence",
    "VerifierEvidenceItem": "local_operator.harness.verifier_evidence",
}


def __getattr__(name: str) -> Any:
    """Resolve a deferred re-export on first access, then cache it.

    Only names in :data:`_LAZY_REEXPORTS` resolve here; anything else is an
    ``AttributeError`` naming the module, so a typo fails like a typo instead
    of returning a falsy object a caller would pass onward.
    """
    module_path = _LAZY_REEXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_path), name)
    globals()[name] = value
    return value


class SessionOpenRefused(RuntimeError):
    """A session may not be opened from where this call is running.

    Today the one source is the agent-shell rule (``agent_shell.py``): a
    command an agent's tool call started may not open top-level sessions unless
    its session holds ``task`` (the 2026-09-19 relaxation) — and without this
    guard the SDK would be a way around a rule the CLI enforces. The message is
    the CLI's own, verbatim, so the two cannot describe one rule two ways.
    """


#: The notification kill switch, read FRESH by ``tui.notify`` on every send.
#: Spelled here (and drift-checked by a test against
#: ``tui.notify.ENV_DISABLE``) rather than imported, because importing
#: ``tui.notify`` pulls the terminal and settings modules, and this module
#: keeps its import graph small.
_NO_NOTIFICATIONS_ENV = "LOCAL_OPERATOR_NO_NOTIFICATIONS"

#: One entry per session-root group currently LIVE in this process (root →
#: refcount). The single-root rule (§4.3 of the design) is enforced against
#: THIS table rather than declared: a process must not host sessions from two
#: different roots simultaneously, because components resolve ``paths.*`` at
#: call time and the environment can only be scoped to one root at a time.
#: ``open_session`` registers for its whole ``async with`` body; ``deliver``
#: and ``spawn_session`` register for the engagement's duration — their scope
#: holds the process environment across awaits too, so they must make a
#: concurrent different-root call refuse exactly as a live session does.
_ACTIVE_ROOTS: dict[Path, int] = {}

#: Stream terminator. A sentinel rather than ``None`` so a session can never
#: end a stream by emitting an event shaped like the shutdown marker.
_STREAM_CLOSED: Any = object()


# ---------------------------------------------------------------------------
# Roots: scoping, assertions, single-root enforcement
# ---------------------------------------------------------------------------


def _guard_agent_shell() -> None:
    """Apply the CLI's agent-shell policy to session-creating calls.

    Reads ``agent_shell.py``'s live inventory rather than re-implementing it:
    the refusal and its allowance (``task`` in the session's own tool inventory,
    or the documented QA escape) are one fact in one place, so a change there
    reaches the SDK without an edit here.
    """
    from local_operator.agent_shell import exec_session_refusal

    refusal = exec_session_refusal()
    if refusal:
        raise SessionOpenRefused(refusal)


def _check_single_root(roots: SessionRoots, *, allow_multi_root: bool) -> None:
    """Refuse a second, different root while another one is live.

    Checked against :data:`_ACTIVE_ROOTS`, which tracks the roots of live
    operations — open sessions and in-flight deliveries alike; a process that
    has finished every one of them may move on to another root. Registration
    goes through :func:`_live_root` (never a bare call to this), so the check
    and the registration stay one synchronous step. ``allow_multi_root=True``
    is the deliberate escape for a caller that knows what it is doing (a test
    harness for two stores, or a migration tool); it is a parameter rather
    than a default because the failure it prevents is silent — two live
    roots' lazy resolvers disagreeing about which store they are reading.
    """
    mine = roots.config_path
    others = sorted(str(path) for path in _ACTIVE_ROOTS if path != mine)
    if others and not allow_multi_root:
        raise SessionIsolationError(
            f"this process already hosts a session on {others[0]!r}; one SessionRoots per "
            f"process is the contract (components resolve paths from the environment at call "
            f"time). Finish that session, or pass allow_multi_root=True if the overlap is "
            f"deliberate."
        )


@contextmanager
def _live_root(roots: SessionRoots, *, allow_multi_root: bool) -> Iterator[None]:
    """Register ``roots`` as live for the duration; refuse a second, different root.

    Every path that scopes the process environment to a root enters through
    here — ``open_session`` for its ``async with`` body, ``deliver`` and
    ``spawn_session`` for the engagement — because the environment can carry
    one root at a time, and a delivery's scope holds it across awaits exactly
    as a live session does. The check and the registration are ONE synchronous
    step (nothing may ``await`` between them), which is what makes two
    different roots live at once unreachable rather than unlikely. Refcounted
    per root: same-root overlap is allowed — the environment layers compose
    (see :func:`_scoped_process_env`) — and the last exit clears the entry.
    """
    _check_single_root(roots, allow_multi_root=allow_multi_root)
    key = roots.config_path
    _ACTIVE_ROOTS[key] = _ACTIVE_ROOTS.get(key, 0) + 1
    try:
        yield
    finally:
        _ACTIVE_ROOTS[key] -= 1
        if _ACTIVE_ROOTS[key] <= 0:
            del _ACTIVE_ROOTS[key]


#: The sentinel a scope layer uses when a key must be ABSENT for its duration
#: (the ``CMUX_*``/``LOP_*`` strips) — not ``None``, a real snapshot value
#: meaning "was absent" on :data:`_ENV_BASE`.
_ENV_REMOVE: Any = object()

#: Per-key layers of every live ``_scoped_process_env`` scope: key → [(scope,
#: desired value or ``_ENV_REMOVE``), ...] in entry order. A scope is NOT a
#: plainly nested ``with`` — same-root operations overlap across ``await``
#: points and may exit out of order (a delivery finishing while a sibling is
#: mid-flight is ordinary), and under a save/restore pair the earlier exit
#: would restore values captured before the sibling entered: the sibling then
#: reads a root it did not declare, and the later exit leaks it past both
#: scopes. Each scope therefore owns a layer and the effective value is the
#: TOPMOST layer's, so exits compose exactly in any order. Different-root
#: overlap never reaches here — :func:`_live_root` refuses it first.
_ENV_LAYERS: dict[str, list[tuple["_EnvScope", Any]]] = {}

#: The value each layered key returns to once its LAST layer is gone (``None``
#: = the key was absent). Captured at the first layer's entry — the only value
#: every exit ordering agrees on.
_ENV_BASE: dict[str, str | None] = {}


def _apply_env_layer(key: str) -> None:
    """Set ``key`` from its topmost live layer, or its base value once none live."""
    layers = _ENV_LAYERS[key]
    desired: Any = layers[-1][1] if layers else _ENV_BASE[key]
    if desired is _ENV_REMOVE or desired is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = desired


class _EnvScope:
    """One environment-scope layer; see :data:`_ENV_LAYERS` for the model."""

    __slots__ = ("desired",)

    def __init__(self) -> None:
        self.desired: dict[str, Any] = {}

    def __enter__(self) -> "_EnvScope":
        for key, desired in self.desired.items():
            if key not in _ENV_LAYERS:
                _ENV_BASE[key] = os.environ.get(key)
                _ENV_LAYERS[key] = []
            _ENV_LAYERS[key].append((self, desired))
            _apply_env_layer(key)
        return self

    def __exit__(self, *exc_info: Any) -> None:
        for key in self.desired:
            layers = _ENV_LAYERS[key]
            layers[:] = [entry for entry in layers if entry[0] is not self]
            _apply_env_layer(key)
            if not layers:
                del _ENV_LAYERS[key]
                del _ENV_BASE[key]


@contextmanager
def _scoped_process_env(
    roots: SessionRoots, *, for_child: bool = False, notifications: bool | None = None
):
    """Point the process environment at ``roots`` for the duration, then restore.

    This is the mechanism the design pins for components that still resolve
    ``paths.config_dir()``/``paths.agent_home_dir()`` at call time (skill roots,
    caches, profile seeds): scope, let the real resolvers answer, and assert the
    answers. The scope is the PROCESS environment, so it must be held by one
    root at a time — that is what :func:`_live_root` enforces — and it keeps a
    refcounted per-key layer (see :data:`_ENV_LAYERS`) rather than a
    save/restore pair, because more than one same-root operation may be
    suspended inside its scope at once.

    ``for_child=True`` additionally prepares the environment a SPAWNED child
    will inherit — engage spawns the runtime itself, so this is the only place
    the child's environment can be fixed:

    * ``HOME`` becomes ``roots.agent_home``. Every ``~``-derived path in the
      child (the model-listing cache is the one that bites) then lands inside a
      root the caller declared. Deriving ``HOME`` from ``config_dir.parent`` is
      tempting for home-shaped layouts and wrong for the rest: it can leave the
      declared roots entirely, which is how the real home gets touched.
    * ``CMUX_*`` and ``LOP_*`` are stripped — the two prefixes a lop parent
      exports that are read by the CHILD product rather than only by a terminal
      (AGENTS.md §Isolating a run: a headless TUI that inherits
      ``CMUX_WORKSPACE_ID`` renames the operator's real cmux workspaces, and
      ``LOP_MOBILE_CHILD_*`` silently steers which session a child believes it
      is). Both are re-established deliberately by the spawn path below. The
      strip masks every such key a LIVE sibling layer knows about, not only
      the ones present at this scope's entry, so a sibling exiting first
      cannot un-strip the child mid-flight.
    * ``LOCAL_OPERATOR_NO_NOTIFICATIONS`` is set unless the caller opted in —
      "nobody is watching" is the honest default for a spawned SDK session, and
      the switch is read fresh by every notify leg in the child.
    """
    scope = _EnvScope()
    scope.desired[CONFIG_DIR_ENV] = str(roots.config_path)
    scope.desired[AGENT_HOME_ENV] = str(roots.agent_home_path)
    if for_child:
        scope.desired["HOME"] = str(roots.agent_home_path)
        # The strip's key set: everything matching the two prefixes in the
        # environment now OR in a live layer — the second half is what keeps a
        # key masked after the sibling that first removed it exits.
        for key in {*os.environ, *_ENV_LAYERS}:
            if key.startswith(("CMUX_", "LOP_")):
                scope.desired[key] = _ENV_REMOVE
        if notifications is not True:
            scope.desired[_NO_NOTIFICATIONS_ENV] = "1"
    with scope:
        yield


def _under(path: Path, parent: Path) -> bool:
    """Whether ``resolved`` ``path`` equals or sits under ``parent`` (resolved).

    Compared resolved on BOTH sides: the /tmp -> /private/tmp symlink on macOS
    is exactly the case a spelled-path prefix check misses.
    """
    return path == parent or parent in path.parents


def _check_resolved_roots(roots: SessionRoots) -> None:
    """Assert the environment resolves to the declared roots; fail loudly.

    Three checks, in the order the design states them:

    1. The uid-default roots are refused unless the caller opted in
       (``allow_ambient=True``) — a programmatic session that "just happens"
       to target the operator's real store is the incident class this whole
       module's isolation exists for, and making the caller SAY SO is the
       cheapest way to keep it unrepresentable by accident. "Default" is
       answered against the uid's passwd home (``uid_home_dir``), never
       ``Path.home()``: an isolated run's ``$HOME`` lies, and comparing against
       it would conclude the default and reuse the real paths.
    2. The resolved config dir and agent home equal what was declared. They can
       only differ if some component ignored the scoped environment; when one
       does, this raises naming what it resolved instead of proceeding.
    3. The cache root — which derives from ``$HOME`` independently of the two
       overrides, so the scoping above cannot force it — must land under a
       declared root, under ``agent_home``, or under a ``HOME`` that is itself
       redirected away from the uid default. A cache resolving to the operator's
       real home while the session believes it is isolated is precisely the
       "looks isolated" state the design refuses; the remedy is in the message
       (redirect ``HOME``, the reliable method from AGENTS.md, or opt in).
    """
    from local_operator import paths
    from local_operator.model.catalogue import default_cache_dir

    if not roots.allow_ambient:
        if roots.config_path == roots.default_config_path:
            raise SessionIsolationError(
                f"SessionRoots.config_dir {roots.config_path} is this uid's DEFAULT config "
                "dir — the operator's real store. Pass SessionRoots(..., allow_ambient=True) "
                "to target it deliberately, or point the session somewhere else."
            )
        if roots.agent_home_path == roots.default_agent_home_path:
            raise SessionIsolationError(
                f"SessionRoots.agent_home {roots.agent_home_path} is this uid's DEFAULT "
                "agent home; pass allow_ambient=True to target it deliberately."
            )

    resolved_config = paths.config_dir().expanduser().resolve()
    if resolved_config != roots.config_path:
        raise SessionIsolationError(
            f"configuration resolved to {resolved_config}, not the declared "
            f"{roots.config_path}: something ignored the scoped environment. Refusing to "
            f"continue — this is the misconfiguration class the roots exist to make "
            f"impossible, not a warning to log."
        )
    resolved_agent_home = paths.agent_home_dir().expanduser().resolve()
    if resolved_agent_home != roots.agent_home_path:
        raise SessionIsolationError(
            f"agent home resolved to {resolved_agent_home}, not the declared "
            f"{roots.agent_home_path}: something ignored the scoped environment."
        )

    if roots.allow_ambient:
        return
    cache_root = default_cache_dir().resolve()
    if _under(cache_root, roots.config_path) or _under(cache_root, roots.agent_home_path):
        return
    uid_home = roots.default_config_path.parent  # uid home, resolved
    process_home = os.environ.get("HOME")
    redirected = bool(process_home) and Path(process_home).expanduser().resolve() != uid_home
    if redirected:
        # The caller redirected HOME (the reliable isolation method); the cache
        # then sits under the scratch home, not under the operator's.
        return
    raise SessionIsolationError(
        f"the model-listing cache resolves to {cache_root}, outside the declared roots, "
        f"while HOME is this uid's real home — a run like this reads and writes the "
        f"operator's cache while looking isolated. Redirect HOME to the session's scratch "
        f"home (AGENTS.md §Isolating a run), or pass SessionRoots(..., allow_ambient=True)."
    )


# ---------------------------------------------------------------------------
# Approval policy installation
# ---------------------------------------------------------------------------


def _install_approval_policy(session: Any, policy: ApprovalPolicy) -> None:
    """Install the gates ``policy`` names, via ``set_approval_handler``.

    The mapping table is :class:`ApprovalPolicy`'s docstring; the enforcement
    points are the session's own (``Session._tool_approval_gate`` consults a
    declared-and-unattended inventory before the base gate; ``yolo`` skips the
    gate object entirely), so this function only chooses WHAT to install:

    * ``refuse`` — a two-argument gate that raises
      ``ApprovalUnavailableError``. Typed, like exec's non-tty gate: the call
      sites render "nobody could ask" with its remedies rather than the
      "user denied" copy meant for a person who answered.
    * ``auto`` — an always-true gate, the same posture ``--yolo`` installs.
    * ``callback`` — the caller's function, exactly as a full front end's.
    * ``declared`` — the inventory (installed earlier, ``unattended=True``)
      answers its own members; the base gate installed here is the typed
      refusal, so anything that reaches the gate is refused the honest way.
      Deterministic on purpose: the SDK installs refusal rather than letting a
      developer's tty inherit exec's interactive y/N prompt, because a library
      must not block on a terminal its caller never agreed to lend.
    """
    from local_operator.harness.approval import ApprovalUnavailableError

    if policy.mode == "callback":
        session.set_approval_handler(policy.handler)
        return
    if policy.mode == "auto":
        session.set_approval_handler(_auto_approve_gate)
        return
    session.set_approval_handler(_make_refuse_gate(ApprovalUnavailableError))


async def _auto_approve_gate(
    tool_name: str,
    description: str,
    *,
    taint_raised: bool = False,
    bridge_latched: bool = False,
) -> bool:
    """The ``auto()`` posture: every gated call is approved — except a person-only gate.

    Accepts the Team Bridge flags so a latched session keeps the auto posture
    the embedder chose: closed for ask mode; accepted risk in auto/yolo
    (docs/security/team-bridge-egress.md, "Status").

    PERSON-ONLY GATES (``harness.approval.never_auto_approved``: an account
    profile save, a community post). ``auto()`` is the embedder's consent to
    tool calls, not to public speech under the owner's name or a rewrite of
    account-wide agents, and there is no person on this gate to ask — so it
    raises the typed refusal ``refuse()`` uses rather than answering. ``--yolo``
    fails closed the same way (``session_factory._make_request_approval``);
    review R1-2 found this the one auto mode that did not.
    """
    from local_operator.harness.approval import ApprovalUnavailableError
    from local_operator.harness.bridge_egress import ApprovalGrant, session_grant_covers

    # The shared predicate every auto path asks (the TUI's approve-all and
    # desktop full-auto included), so the person-only list lives in one place.
    if not session_grant_covers(ApprovalGrant(auto=True), title=tool_name):
        raise ApprovalUnavailableError(
            tool_name,
            "ApprovalPolicy.auto() does not answer this gate: it needs a person "
            "(use ApprovalPolicy.callback() to present it)",
        )
    return True


def _make_refuse_gate(error_type: type[Exception]) -> Callable[..., Any]:
    """Build the ``refuse()`` gate bound to the harness's typed refusal.

    A closure rather than a module-level function so the ``local_operator.harness``
    import stays function-local (see the module's import contract); the
    signature is deliberately the narrow two-argument shape, which
    ``harness.approval._job_id_style`` reads and passes accordingly.
    """

    async def refuse(tool_name: str, description: str) -> bool:
        raise error_type(
            tool_name,
            "this SDK session was opened with ApprovalPolicy.refuse() and no approval "
            "surface is attached",
        )

    return refuse


# ---------------------------------------------------------------------------
# Construction — the same helpers exec runs, in exec's order
# ---------------------------------------------------------------------------


async def _build_session(
    spec: SessionSpec, roots: SessionRoots, *, mode: str, world_root: Path | None = None
) -> Any:
    """Build one session from ``spec`` — construction plus post-open attachment.

    The sequence mirrors ``exec_session.run_session``'s call into
    ``exec_startup``: ``resolve_startup`` validates and resolves the team
    against THIS root before anything is constructed, then, post-open, team →
    profile → tool inventory → goal → name. It calls the same ``Session``
    methods ``apply_startup`` calls, in the same order, rather than
    ``apply_startup`` itself for one reason, stated so nobody "fixes" it back:
    ``apply_startup`` derives a declared inventory's stand-as-approval from
    ``not control and not stdin.isatty()`` — a *terminal* — and an SDK process
    has no terminal whose state may speak for its caller. The SDK's
    ``ApprovalPolicy`` is the deterministic source for that bit
    (``stands_as_approval``), and installing the inventory through
    ``set_tool_inventory`` is one-way, so the decision has to be made at the
    single call, not corrected afterwards.
    """
    from local_operator.agents import AgentRegistry
    from local_operator.config import ConfigManager
    from local_operator.exec_startup import (
        declared_tool_inventory,
        parse_tool_inventory,
        resolve_startup,
    )
    from local_operator.session_factory import HostingNotConfiguredError, create_session

    runner_args = spec.to_runner_args()
    # Resolves the team/profile names against the SCOPED config dir, so a
    # scratch root cannot resolve the operator's teams by accident.
    try:
        team = resolve_startup(runner_args)
    except ValueError as error:
        # The preflight is SHARED with the CLI, so it refuses in the CLI's
        # exception type — a plain ``ValueError``, e.g. ``--profile`` combined
        # with ``--team`` since issue #2014, or a name that does not resolve.
        # The SDK promises its OWN type for invalid input (``SessionSpecError``,
        # what a caller writes ``except`` for), so it is re-raised here rather
        # than changed at the shared seam, which would move the CLI's contract
        # too (agent review round 1, NIT-2).
        raise SessionSpecError(str(error)) from error

    config_manager = ConfigManager(config_dir=roots.config_path)
    agent_registry = AgentRegistry(config_dir=roots.config_path)

    def startup_refusal_locale() -> str:
        # The SDK still raises a plain, one-argument SessionSpecError: the
        # envelope is an internal rendering boundary, not a new exception API.
        # Only refusals pay for locale imports/reads, AFTER public root isolation.
        # Reuse this already-scoped manager; None would make the resolver build
        # another manager (and potentially repair config/load credentials).
        from local_operator.i18n.resolve import DEFAULT_LANGUAGE, resolve_language

        language = config_manager.get_config().values.get("language")
        return resolve_language(language if isinstance(language, str) else DEFAULT_LANGUAGE)

    def startup_refusal_text(message: "Msg") -> str:
        from local_operator.i18n.messages import render

        return render(message.code, message.params, locale=startup_refusal_locale())

    def startup_cause_text(error: BaseException) -> str:
        # WHY this exists: a refusal frame is catalogued and renders in the
        # resolved locale, but its ``{error}`` slot carries a CAUSE, and the one
        # owned cause on this path is an exception whose ``str``/args are English
        # by contract (``HostingNotConfiguredError``, unchanged on purpose).
        # Splicing ``str(error)`` therefore left the single sentence WE author
        # English inside an otherwise translated refusal — visible the moment a
        # non-English locale is selected.
        #
        # Ownership is tested by exact type AND the catalogued English source:
        # a subclass names a DIFFERENT condition with different text, and a
        # foreign exception's text is not ours to translate, so both must keep
        # passing through untouched. Comparing against the catalogue rather
        # than a copied literal keeps the test from drifting away from the
        # exception's own sentence (a test pins the two together).
        from local_operator.i18n import catalogues
        from local_operator.i18n.keys import wire_errors_hosting
        from local_operator.i18n.messages import render

        message = wire_errors_hosting.not_configured()
        if type(error) is HostingNotConfiguredError:
            try:
                source = catalogues.load_catalogue("en", "wire.errors.hosting").get(message.code)
            except (catalogues.CatalogueNotFound, catalogues.CatalogueInvalid):
                # A degraded catalogue must not turn a refusal into a different
                # failure: an unreadable namespace simply means "not ours here".
                source = None
            if source is not None and str(error) == source:
                return render(message.code, message.params, locale=startup_refusal_locale())
        return str(error)

    # ``Any`` on purpose: ``create_session``'s declared return is
    # ``SessionProtocol``, and the attachment calls below (``attach_team``,
    # ``attach_agent_profile``, ``set_tool_inventory``) are concrete-Session
    # members the protocol deliberately omits — ``exec_session.apply_startup``
    # takes the same view for the same reason.
    factory_args = spec.to_namespace()
    # Only a declaration known before attachment can bound construction. A
    # role/team may supply its own inventory later; let that path resolve as
    # usual. This hint never grants approval or replaces set_tool_inventory.
    construction_names = parse_tool_inventory(runner_args.tools)
    if construction_names is None and spec.approvals.mode == "declared":
        construction_names = spec.approvals.tools
    if mode == "own" and construction_names is not None:
        factory_args.construction_tools = frozenset(construction_names)
    if spec.birth_effort is not None:
        # The pinned exec adapter has no birth fields. Carry the SDK's explicit
        # selection separately so the factory can honor it without changing
        # omitted settings or other surfaces' auto-effort precedence.
        factory_args.birth_effort = spec.birth_effort
        factory_args.prefer_birth_effort = True
    try:
        create_kwargs: dict[str, Any] = {
            "has_ui": mode == "attach",
            "cwd": str(roots.cwd_path),
            "world_root": world_root,
        }
        if not spec.include_tool_intent:
            create_kwargs["include_tool_intent"] = False
        if not spec.include_resources_catalog:
            create_kwargs["include_resources_catalog"] = False
        session: Any = await create_session(
            factory_args,
            config_manager,
            agent_registry,
            **create_kwargs,
        )
    except HostingNotConfiguredError as error:
        if mode != "attach":
            raise
        # The factory's hosting preflight runs BEFORE the attach branch below
        # can read ``owns_runtime`` (a cold id falls through to the full local
        # build), so in a root with no hosting configured the remedy the attach
        # contract promises would never run. Refused with both facts: no live
        # runtime is serving the id, and this root cannot start one until its
        # hosting is configured — which is also why spawn_session()/deliver()
        # cannot be the next step here yet.
        from local_operator.i18n.keys import wire_errors_sdk_startup

        raise SessionSpecError(
            startup_refusal_text(
                wire_errors_sdk_startup.attach_hosting_unconfigured(
                    resume=repr(spec.resume), error=startup_cause_text(error)
                )
            )
        ) from error

    if spec.radient_saver is not None:
        from local_operator.saver.command import refusal_text, set_saver_choice

        # A program asked for a state the gate will not honour (signed out, mode
        # off, empty balance). The writer refuses to journal it, and a caller
        # that is told nothing would build a session whose stated policy is not
        # in effect — the one thing a programmatic caller cannot check for
        # itself, so it is an error rather than a warning.
        result = await set_saver_choice(session, spec.radient_saver)
        if not result.written:
            await session.dispose()
            raise SessionSpecError(refusal_text(result.decision))
    if mode == "attach":
        # A viewer, or nothing. create_session(has_ui=True) hands back an
        # AttachedSession only when a live runtime already owns the id; a cold
        # id falls through to an in-process owner, which is NOT what
        # mode="attach" promises — dispose it and say so rather than
        # silently returning something that will write.
        if getattr(session, "owns_runtime", False):
            await session.dispose()
            from local_operator.i18n.keys import wire_errors_sdk_startup

            raise SessionSpecError(
                startup_refusal_text(
                    wire_errors_sdk_startup.attach_runtime_missing(resume=repr(spec.resume))
                )
            )
        return session

    # A programmatically driven session: same TTL reasoning as exec
    # (``exec_session.run_session``). A caller that idles between deliveries
    # trips the long-gap rule once and is back on the main-thread 1h. A
    # ``workstream`` spec, and a session with a team attached (its manager idles
    # while subagents work), are excluded for the same measured reasons as
    # exec's. Only this in-process owner is marked: ``spawn_session`` /
    # ``deliver`` sessions run in a runtime process and keep the normal rules.
    from local_operator.providers.anthropic_cache_ttl import mark_automation_session

    #
    # A ``SessionSpec(resume=…)`` carries no ``team``, but the constructor's
    # attachment restore has already re-attached the session's stored team
    # (or recorded it as ``_unresolved_team`` until its definition lands), so
    # the live session is checked too (agent review round 2, MAJOR-1).
    if (
        not spec.workstream
        and team is None
        and getattr(session, "active_team", None) is None
        and not getattr(session, "_unresolved_team", "")
    ):
        mark_automation_session(session)
    if team is not None:
        session.attach_team(team)
    if spec.profile:
        if not session.attach_agent_profile(spec.profile):
            from local_operator.i18n.keys import wire_errors_sdk_startup

            raise SessionSpecError(
                startup_refusal_text(
                    wire_errors_sdk_startup.profile_attach_failed(profile=repr(spec.profile))
                )
            )
    inventory = declared_tool_inventory(session, runner_args)
    if spec.approvals.mode == "declared":
        # The policy's own list is the declaration when spec.tools does not
        # name one — the design's example spells the bound as
        # ``approvals=ApprovalPolicy.declared([...])`` and nothing else. If
        # BOTH name a list they must agree: two spellings of one bound are the
        # second place for it to drift, and the session refuses a widening
        # re-declaration anyway (set_tool_inventory is one-way), so agreeing
        # here is what keeps that refusal from becoming a startup failure.
        policy_tools = spec.approvals.tools
        if inventory is None:
            inventory = policy_tools
        elif tuple(inventory) != policy_tools:
            from local_operator.i18n.keys import wire_errors_sdk_startup

            raise SessionSpecError(
                startup_refusal_text(
                    wire_errors_sdk_startup.tool_inventory_mismatch(
                        spec_tools=str(tuple(inventory)), policy_tools=str(policy_tools)
                    )
                )
            )
    if inventory is not None:
        if spec.respect_tool_deferral:
            session.set_tool_inventory(
                inventory,
                unattended=spec.approvals.stands_as_approval,
                respect_deferral=True,
            )
        else:
            session.set_tool_inventory(inventory, unattended=spec.approvals.stands_as_approval)
    if spec.goal is not None:
        session.set_goal(spec.goal)
    if spec.name is not None:
        session.set_conversation_name(spec.name)
    if spec.output_format is not None:
        # The output contract, applied through the same post-open session
        # method exec installs it with — see the docstring above for why this
        # path calls the method rather than ``apply_startup``. Validation is
        # ``OutputContract``'s (the one validator both paths share); a refused
        # contract surfaces as ``SessionSpecError``, the spec surface's own
        # error type, so callers catch one class.
        from local_operator.output_contract import (
            OutputContract,
            OutputContractError,
            OutputFormat,
        )

        try:
            contract = OutputContract(
                # ``SessionSpec.__post_init__`` has already refused any value
                # outside its ``_OUTPUT_FORMATS`` mirror of this vocabulary, so
                # the cast is the annotation catching up with a CHECKED value —
                # ``OutputContract.__post_init__`` re-checks it regardless.
                format=cast(OutputFormat, spec.output_format),
                schema=spec.output_schema,
                retries=2 if spec.output_retries is None else spec.output_retries,
            )
        except OutputContractError as error:
            raise SessionSpecError(str(error)) from error
        session.set_output_contract(contract)
    # Shape only: the wait itself is the session's first-turn MCP gate
    # (``session/declared_mcp_ready.py``); this tells it an SDK owner wants
    # every configured server, not just declared ones, or (None) no wait.
    session.set_first_turn_mcp_wait(spec.mcp_ready_timeout_s)
    # An SDK prompt is a program's input, not a person's: nobody reads a reply
    # in between, so the owed-reply force must not refuse its ``wait`` calls.
    session.exempt_owed_reply()
    if spec.public_research is not None:
        session.set_public_research(spec.public_research)
    if hasattr(session, "set_completion_verification"):
        try:
            try:
                session.set_completion_verification(
                    spec.completion_verification,
                    effort=spec.completion_verification_effort,
                    screenshot_provider=spec.completion_screenshot_provider,
                    strategy=spec.completion_verification_strategy,
                )
            except TypeError:
                session.set_completion_verification(
                    spec.completion_verification,
                    effort=spec.completion_verification_effort,
                    screenshot_provider=spec.completion_screenshot_provider,
                )
        except ValueError as error:
            raise SessionSpecError(str(error)) from error
    _install_approval_policy(session, spec.approvals)
    return session


def _assert_session_dir_under_root(session: Any, roots: SessionRoots) -> None:
    """The store-path canary: the created session's directory must be in-root.

    The transcript path is the one durable artifact the session itself reports,
    so it is what "prove it inherited the root" checks against — not a config
    read. A session whose transcript landed outside the declared root is the
    silent-misconfiguration shape this facade exists to refuse.
    """
    transcript_path = getattr(session, "transcript_path", None)
    if transcript_path is None:  # a reduced host with an in-memory store
        return
    directory = Path(transcript_path).parent.resolve()
    if not (_under(directory, roots.config_path) or _under(directory, roots.agent_home_path)):
        raise SessionIsolationError(
            f"the session's own directory {directory} landed outside the declared roots; "
            f"refusing to hand back a session that is not in the store you asked for."
        )


def _resolve_world_root(spec: SessionSpec, roots: SessionRoots) -> Path | None:
    """Normalize and validate ``spec.world_root`` ONCE, before construction.

    The world boundary is a two-sided contract, and this preflight is where
    both sides are checked — before discovery walks a tree, before a provider
    is configured, before anything can be allocated:

    * the model's working directory must lie INSIDE the world (the world is
      the project scope the model may see);
    * the store roots (``config_dir``, ``agent_home``) must lie OUTSIDE it —
      they carry controller state (credentials, transcripts, the isolated
      registries) — and the refusal names both directions, because a world
      nested inside controller state is the same defect wearing the other
      spelling;
    * on a host where the kernel sandbox is the enforcement in play, neither
      store root may lie inside a tree that sandbox must expose read-only to
      shell children (``/private/var/folders`` — where ``tempfile`` puts the
      common case — and the other machinery paths): a confined child could
      read controller state there regardless of the root, because a broad
      ``allow`` defeats a specific ``deny`` in seatbelt (measured in both
      rule orders), so the profile CANNOT carve the stores back out. The
      layout is refused here, before anything is allocated, and the message
      names the responsible subtree — a durable path like the home directory
      is the supported shape; ``None`` is untouched.
    * the world is resolved (symlinks, ``..``) exactly like every other root
      so no comparison can be fooled by a path spelling — the same rule
      ``SessionRoots`` states for its own fields.

    ``None`` returns ``None`` without touching the filesystem: the default
    path ordinary sessions take must stay side-effect-free.
    """
    if spec.world_root is None:
        return None
    world = Path(spec.world_root).expanduser().resolve()

    def _inside(candidate: Path, root: Path) -> bool:
        return candidate == root or candidate.is_relative_to(root)

    if world == Path(world.anchor):
        raise SessionSpecError("world_root must not be a filesystem root")
    cwd = roots.cwd_path
    if not _inside(cwd, world):
        raise SessionSpecError(
            f"world_root {world} does not contain the session's cwd {cwd}; the world is "
            "the model's project scope and its cwd must live inside it"
        )
    for label, path in (("config_dir", roots.config_path), ("agent_home", roots.agent_home_path)):
        if _inside(path, world):
            raise SessionSpecError(
                f"world_root {world} contains the {label} {path}; controller state must "
                "stay outside the model's world"
            )
        if _inside(world, path):
            raise SessionSpecError(
                f"world_root {world} sits inside the {label} {path}; the world must be a "
                "scope of its own, not a folder inside controller state"
            )
    # The kernel boundary cannot protect the stores wherever the sandbox has
    # to expose a whole machinery tree: seats measure an allow as defeating a
    # deny (see ``kernel_exposed_read_subtrees``), so a store under one of
    # those trees would be readable by the confined shell no matter what the
    # profile says. Refuse the layout instead — the fail-closed direction.
    # Gated on the sandbox actually being the enforcement: on a host without
    # it, confined shells are refused outright (``spawn_refusal``), so there
    # is no kernel path to guard.
    from local_operator.tools.confinement import (
        kernel_exposed_read_subtrees,
        sandbox_unavailable_reason,
    )

    if sandbox_unavailable_reason() is None:
        exposed = kernel_exposed_read_subtrees()
        stores = (
            ("config_dir", roots.config_path),
            ("agent_home", roots.agent_home_path),
        )
        for label, path in stores:
            for subtree in exposed:
                if path == subtree or path.is_relative_to(subtree):
                    raise SessionSpecError(
                        f"world_root {world}: the {label} {path} lies under {subtree}, a "
                        "tree the kernel sandbox must expose read-only to shell children; "
                        "a confined child could read controller state there and the sandbox "
                        "profile cannot carve it back out. Place the world and its stores "
                        "outside these trees (a durable path such as the home directory "
                        "works), or run on a host where confined shells are refused."
                    )
    try:
        world.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as error:
        raise SessionSpecError(f"world_root {world} is not usable: {error}") from error
    return world


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


# TYPE-ONLY surface: overloads that describe the DECORATED context manager.
# The implementation below is untouched -- same ``@asynccontextmanager``, same
# body, same runtime behaviour -- so this hunk changes what the SDK EXPOSES TO
# TYPE CHECKERS and nothing else. WHY it exists (review round 1, R1): the
# owning methods live on ``OwningSessionProtocol``, NOT on the shared
# ``SessionProtocol`` (widening the shared protocol forced every conformer to
# grow stubs), so a default-own caller must be typed as an OWNER to call
# ``subscribe_requests``/``shutdown_owned_work`` without Any/cast, an attach
# caller must be typed as the viewer (which has no owning surface), and a
# dynamic-mode caller keeps the base type and narrows explicitly. Ordinary
# ``def`` overloads, because the decorated result is an
# ``AbstractAsyncContextManager``, not a coroutine. Annotation-only; the
# sibling ``sdk.py`` owner (PR2273) was told exactly this hunk is coming.
@overload
def open_session(
    spec: SessionSpec,
    *,
    roots: SessionRoots,
    mode: Literal["own"] = "own",
    allow_multi_root: bool = False,
    verbose: bool = False,
    warm_tool_prefix: bool = False,
) -> AbstractAsyncContextManager[OwningSessionProtocol]: ...


@overload
def open_session(
    spec: SessionSpec,
    *,
    roots: SessionRoots,
    mode: Literal["attach"],
    allow_multi_root: bool = False,
    verbose: bool = False,
) -> AbstractAsyncContextManager[ViewerSessionProtocol]: ...


@overload
def open_session(
    spec: SessionSpec,
    *,
    roots: SessionRoots,
    mode: Literal["own", "attach"],
    allow_multi_root: bool = False,
    verbose: bool = False,
) -> AbstractAsyncContextManager[SessionProtocol]: ...


@asynccontextmanager
async def open_session(
    spec: SessionSpec,
    *,
    roots: SessionRoots,
    mode: Literal["own", "attach"] = "own",
    allow_multi_root: bool = False,
    verbose: bool = False,
    warm_tool_prefix: bool = False,
) -> AsyncIterator["SessionProtocol"]:
    """Open a session against explicit ``roots``; yield it; dispose on exit.

    ``mode="own"`` builds the session in this process (``has_ui=False``) — the
    same shape as ``lop exec`` foreground: if the caller dies, the turn dies.
    A turn that queued a heavy command stays open until it has run, since leaving
    this block would cancel it. A program that keeps the session open and handles
    later turns can opt out with ``session.declare_outlives_turn()``.
    ``mode="attach"`` opens the viewer path for an id whose runtime is already
    live (``spec.resume`` is required; every other spec field is refused) and
    yields the ``AttachedSession``; a cold id is refused with a remedy rather
    than silently becoming an owner.

    ``verbose=True`` subscribes :func:`trace_events` for the session's lifetime
    so tool calls, output validation, turn usage, and terminal status log to
    ``logging.getLogger("local_operator.sdk")`` at ``INFO`` level (unsubscribed
    before ``dispose()``). Default ``False`` emits nothing and adds no
    subscription. Configure a handler in your app (for example,
    ``logging.basicConfig()`` in a standalone script), then enable INFO with
    ``logging.getLogger("local_operator.sdk").setLevel(logging.INFO)``.

    Experimental (owner only): ``warm_tool_prefix=True`` may re-offer a
    previously published built-in ``library`` schema at a matching native
    Bedrock Messages dispatch. It is not discovery, permission restore, or a
    guaranteed cache hit. Declared tools, multi-root/ambient sessions, worlds
    with MCP configured, and opaque credential namespaces are ineligible.

    The environment is scoped to ``roots`` for the whole ``async with`` body:
    construction, the caller's turns, and every lazy resolver in between see
    the same root, and it is restored on exit. One process may hold one root at
    a time (``allow_multi_root=True`` to override) — an in-flight delivery
    holds its root the same way; see :func:`_live_root`.

    Exit ``dispose()``s the session. For an owner that ends the turn loop and
    releases the claim (as closing exec does); for a viewer it drops the
    viewer's side without touching the owner.
    """
    if mode not in ("own", "attach"):
        from local_operator.i18n.keys import wire_errors_sdk_spec

        raise SessionSpecError(
            spec_refusal_text(wire_errors_sdk_spec.mode_invalid(mode=repr(mode)))
        )
    if mode == "attach":
        if spec.resume is None:
            from local_operator.i18n.keys import wire_errors_sdk_spec

            raise SessionSpecError(spec_refusal_text(wire_errors_sdk_spec.attach_resume_required()))
        _refuse_attach_extras(spec, warm_tool_prefix=warm_tool_prefix)
    else:
        _guard_agent_shell()

    roots.assert_durable()
    # Preflight the world boundary BEFORE the live-root/scoped-env scopes and
    # anything they construct: a refused layout must fail before discovery,
    # before the provider, before a single byte is generated (see
    # ``_resolve_world_root``).
    world_root = _resolve_world_root(spec, roots)
    with _live_root(roots, allow_multi_root=allow_multi_root):
        with _scoped_process_env(roots):
            _check_resolved_roots(roots)
            session = await _build_session(spec, roots, mode=mode, world_root=world_root)
            unsub_trace: Callable[[], None] | None = None
            prefix_hint = None
            try:
                if mode == "own":
                    _assert_session_dir_under_root(session, roots)
                    if warm_tool_prefix and not allow_multi_root:
                        from local_operator.session.warm_tool_prefix import enrol

                        prefix_hint = enrol(session, spec, roots, world_root)
                if verbose:
                    unsub_trace = trace_events(session)
                yield session
            finally:
                try:
                    if unsub_trace is not None:
                        unsub_trace()
                    if prefix_hint is not None:
                        # Persist while the owner still holds the session lease.
                        prefix_hint.close()
                finally:
                    await session.dispose()


#: ``SessionSpec.mcp_ready_timeout_s``'s default, read from the dataclass so
#: the attach/spawn refusals below cannot drift from it.
_DEFAULT_MCP_READY_TIMEOUT_S = SessionSpec.__dataclass_fields__["mcp_ready_timeout_s"].default


def _refuse_attach_extras(spec: SessionSpec, *, warm_tool_prefix: bool = False) -> None:
    """Attach opens a viewer; nothing but ``resume`` may be set on the spec.

    A viewer observes and steers a session someone else owns. Attaching a team,
    bounding tools, naming the conversation, or carrying an approval policy are
    OWNER edits: the attach path returns before ``_install_approval_policy``,
    so a non-default policy accepted here would never be installed and the
    caller would be left believing in a gate nothing consults. Refused with the
    remedy named rather than ignored: a caller who believes they set a policy
    and finds it inert is the failure shape this SDK refuses to have. The one
    policy attach accepts is the default ``refuse()`` — the preset of a spec
    that never mentioned approvals — and every other preset is refused.
    """
    set_fields = [
        name
        for name, value in (
            ("hosting", spec.hosting),
            ("model", spec.model),
            ("agent_name", spec.agent_name),
            ("agent_id", spec.agent_id),
            ("team", spec.team),
            ("profile", spec.profile),
            ("tools", spec.tools),
            ("name", spec.name),
            ("goal", spec.goal),
            ("birth_effort", spec.birth_effort),
            ("world_root", spec.world_root),
            ("public_research", spec.public_research),
        )
        if value is not None
    ]
    # The first-prompt MCP wait runs in the OWNER's turn loop; a viewer's
    # setting would never be consulted, so only the default passes.
    if spec.mcp_ready_timeout_s != _DEFAULT_MCP_READY_TIMEOUT_S:
        set_fields.append("mcp_ready_timeout_s")  # i18n: ignore spec field identifier
    if warm_tool_prefix:
        set_fields.append("warm_tool_prefix")  # i18n: ignore SDK keyword identifier
    occupancy = [
        name
        for name, value in (
            ("output_format", spec.output_format),
            ("output_schema", spec.output_schema),
            ("output_retries", spec.output_retries),
        )
        if value is not None
    ]
    if occupancy:
        # Enforced by the OWNER runtime, never the viewer: an attach spec that
        # carried enforcement would be inert by construction (the viewer
        # cannot install it), and an inert setting a caller believes in is the
        # failure shape this surface refuses to have.
        from local_operator.i18n.keys import wire_errors_sdk_spec

        raise SessionSpecError(spec_refusal_text(wire_errors_sdk_spec.attach_output_unsupported()))
    # Value equality, deliberately: ``refuse()`` is the default, so a caller
    # who spells it out is indistinguishable from one who does not — and every
    # other preset (auto/declared/callback) is refused, each enum value covered
    # by the parametrized attach test.
    if spec.respect_tool_deferral:
        set_fields.append("respect_tool_deferral")  # i18n: ignore spec field identifier
    if not spec.include_tool_intent:
        set_fields.append("include_tool_intent")  # i18n: ignore spec field identifier
    if not spec.include_resources_catalog:
        set_fields.append("include_resources_catalog")  # i18n: ignore spec field identifier
    if spec.completion_verification != "off":
        set_fields.append("completion_verification")  # i18n: ignore spec field identifier
    if spec.completion_verification_strategy != "deterministic":
        set_fields.append("completion_verification_strategy")  # i18n: ignore spec field identifier
    if spec.completion_verification_effort != "adaptive":
        set_fields.append("completion_verification_effort")  # i18n: ignore spec field identifier
    if spec.completion_screenshot_provider is not None:
        set_fields.append("completion_screenshot_provider")  # i18n: ignore spec field identifier
    if spec.approvals != ApprovalPolicy.refuse():
        set_fields.append("approvals")
    if spec.yolo or spec.train or spec.workstream or set_fields:
        from local_operator.i18n.keys import wire_errors_sdk_spec

        raise SessionSpecError(
            spec_refusal_text(
                wire_errors_sdk_spec.attach_fields_unsupported(
                    fields=", ".join(set_fields) if set_fields else "yolo/train/workstream"
                )
            )
        )


def _refuse_spawn_extras(spec: SessionSpec) -> None:
    """Refuse spec fields the spawn contract cannot deliver, loudly.

    A spawned runtime child is composed from its environment (``process.amain``:
    cwd / provider / model / effort / resume) plus the sidecars its session
    directory already carries. Teams, profiles, tool declarations, names and
    goals are post-open attachment state, and there is no sanctioned channel
    that carries them to a NEW child — so rather than pretending, this raises.
    The composition that DOES work, and is worth naming: open the session
    in-process, attach, dispose, and spawn against the same id — resume
    restores the attachment sidecars, and the runtime child picks them up.
    """
    blockers = [
        name
        for name, value in (
            ("agent_name", spec.agent_name),
            ("agent_id", spec.agent_id),
            ("train", spec.train),
            ("workstream", spec.workstream),
            ("team", spec.team),
            ("profile", spec.profile),
            ("tools", spec.tools),
            ("respect_tool_deferral", spec.respect_tool_deferral),
            ("name", spec.name),
            ("goal", spec.goal),
            ("world_root", spec.world_root),
            ("public_research", spec.public_research),
        )
        if value not in (None, False)
    ]
    # Post-open state like the rest: no channel carries it to a NEW child.
    if not spec.include_tool_intent:
        blockers.append("include_tool_intent")  # i18n: ignore spec field identifier
    if not spec.include_resources_catalog:
        blockers.append("include_resources_catalog")  # i18n: ignore spec field identifier
    if spec.completion_verification != "off":
        blockers.append("completion_verification")  # i18n: ignore spec field identifier
    if spec.completion_verification_strategy != "deterministic":
        blockers.append("completion_verification_strategy")  # i18n: ignore spec field identifier
    if spec.completion_verification_effort != "adaptive":
        blockers.append("completion_verification_effort")  # i18n: ignore spec field identifier
    if spec.completion_screenshot_provider is not None:
        blockers.append("completion_screenshot_provider")  # i18n: ignore spec field identifier
    if spec.mcp_ready_timeout_s != _DEFAULT_MCP_READY_TIMEOUT_S:
        blockers.append("mcp_ready_timeout_s")  # i18n: ignore spec field identifier
    output_fields = [
        name
        for name, value in (
            ("output_format", spec.output_format),
            ("output_schema", spec.output_schema),
            ("output_retries", spec.output_retries),
        )
        if value is not None
    ]
    if output_fields:
        # A spawned runtime child is composed from its environment plus the
        # sidecars its session directory already carries; the contract is
        # post-open session state and has no sanctioned channel to a NEW child
        # (same rule as team/profile/tools/goal). The composition that works
        # is named in the remedy below and in the module docstring.
        from local_operator.i18n.keys import wire_errors_sdk_spec

        raise SessionSpecError(
            spec_refusal_text(
                wire_errors_sdk_spec.spawn_output_unsupported(fields=", ".join(output_fields))
            )
        )
    if spec.yolo:
        blockers.append("yolo")
    if (
        spec.approvals.mode != "refuse"
        or spec.approvals.tools
        or spec.approvals.handler is not None
    ):
        blockers.append("approvals")
    if blockers:
        from local_operator.i18n.keys import wire_errors_sdk_spec

        raise SessionSpecError(
            spec_refusal_text(
                wire_errors_sdk_spec.spawn_fields_unsupported(fields=", ".join(blockers))
            )
        )


def _model_sample(spec: SessionSpec) -> Any:
    """The birth sample an engage carries, or ``None`` when the spec says nothing.

    ``launch._spawn_runtime`` reads a duck-typed sample (``provider``,
    ``model_id``, ``getattr(..., "reasoning_effort", None)``) — the same shape
    the desktop's viewer passes (``network/definitions.py`` calls it "the
    desktop's birth sample"). Building it here is what routes
    ``hosting``/``model``/``birth_effort`` of a NEW session into the runtime
    child: a ``WarmErrand`` is the one engagement arm that carries a sample, so
    a spec with a model warms the id first and then delivers the real errand.

    A FULL pair, or nothing — and that is the spawn contract, not a taste
    choice: ``_spawn_runtime`` writes ``initial_model.provider`` and
    ``.model_id`` to the child's environment UNCONDITIONALLY when a sample is
    present, and ``subprocess`` refuses a ``None`` value (measured: ``TypeError``
    before exec). ``spawn_session`` refuses a half pair up front so this stays
    unreachable from the public surface.
    """
    if not (spec.hosting and spec.model):
        return None
    return SimpleNamespace(
        provider=spec.hosting, model_id=spec.model, reasoning_effort=spec.birth_effort
    )


async def spawn_session(
    spec: SessionSpec,
    *,
    roots: SessionRoots,
    errand: "Errand",
    deadline_s: float | None = None,
    allow_multi_root: bool = False,
) -> "EngageOutcome":
    """Ensure a runtime exists for the spec's session and deliver ``errand``.

    Runtime-hosted, survives the caller: the runtime is a detached
    ``python -m local_operator.session.runtime.process`` child (spawned by the
    sanctioned ``engage_runtime``, never a raw ``Popen``), and the session it
    serves stays attachable by any viewer afterwards. Long-lived programmatic
    work should run under a supervisor (launchd) — the design's own note: a
    spawn from an unsupervised process inherits that process's lifetime story.

    A NEW session id is minted the way viewers mint them
    (``uuid4().hex[:12]`` — the convention ``session_factory``'s adopt path
    documents), the child ADOPTS it, and a ``WarmErrand`` carrying the spec's
    birth sample starts the runtime on the chosen provider/model before the
    real errand is delivered over the same engagement router the phone, ``lop
    send`` and the mesh use. ``spec.resume`` (or ``@latest``) skips the warm
    step: the conversation's own saved selection governs.

    The child inherits the SCOPED environment — explicit roots, ``HOME`` set to
    the agent home, ``CMUX_*``/``LOP_*`` stripped, notifications silenced
    unless opted in — because engage spawns it from this process's environment
    and there is no env parameter to pass. See :func:`_scoped_process_env`.
    """
    _guard_agent_shell()
    roots.assert_durable()
    with _live_root(roots, allow_multi_root=allow_multi_root):
        _refuse_spawn_extras(spec)

        from local_operator.resume import resolve_resume_id
        from local_operator.session.runtime.launch import WarmErrand, engage_runtime

        if spec.resume is None:
            # A HALF model pair is not routable to a new child: the birth
            # sample must carry provider and model together (see
            # ``_model_sample``), and dropping either silently would leave the
            # caller believing the child was born on their selection. Refused
            # with the remedies named.
            if (spec.hosting is None) != (spec.model is None):
                from local_operator.i18n.keys import wire_errors_sdk_spec

                raise SessionSpecError(
                    spec_refusal_text(wire_errors_sdk_spec.spawn_model_pair_required())
                )
            if spec.birth_effort and not (spec.hosting and spec.model):
                from local_operator.i18n.keys import wire_errors_sdk_spec

                raise SessionSpecError(
                    spec_refusal_text(wire_errors_sdk_spec.spawn_birth_effort_pair_required())
                )
            session_id = uuid.uuid4().hex[:12]
        else:
            # '@latest' resolves here, against THIS root, so the id the child
            # adopts is a concrete directory name — never a sentinel.
            session_id = resolve_resume_id(roots.config_path, spec.resume)

        kwargs: dict[str, Any] = {"config_dir": roots.config_path}
        if deadline_s is not None:
            kwargs["deadline_s"] = deadline_s

        with _scoped_process_env(roots, for_child=True, notifications=spec.notifications):
            _check_resolved_roots(roots)
            if spec.resume is None:
                sample = _model_sample(spec)
                await engage_runtime(
                    session_id,
                    str(roots.cwd_path),
                    WarmErrand(
                        initial_model=sample,
                        model_selection_override=bool(spec.hosting or spec.model),
                    ),
                    **kwargs,
                )
            outcome = await engage_runtime(session_id, str(roots.cwd_path), errand, **kwargs)
        return outcome


async def deliver(
    session_id: str,
    *,
    roots: SessionRoots,
    errand: "Errand",
    deadline_s: float | None = None,
    allow_multi_root: bool = False,
) -> "EngageOutcome":
    """Deliver one errand to ``session_id``, ensuring its runtime exists.

    The thin half of :func:`spawn_session`: the same engagement router, no spec
    — for a session that already exists (id or ``@latest``), including cold
    ones whose runtime the engage will start. Carries no birth sample, so a
    cold runtime it starts resolves its model the way the children of
    ``lop exec`` do (config/selection); use ``spawn_session`` when a new
    session must be born on a specific provider/model.

    Delivery is the router's: a live record gets the work over its loopback
    socket; a cold id gets a runtime first, with the same arbitration
    (transcript lease) every front end's engage goes through.
    """
    _guard_agent_shell()
    roots.assert_durable()
    with _live_root(roots, allow_multi_root=allow_multi_root):
        from local_operator.resume import resolve_resume_id
        from local_operator.session.runtime.launch import engage_runtime

        resolved_id = resolve_resume_id(roots.config_path, session_id)
        kwargs: dict[str, Any] = {"config_dir": roots.config_path}
        if deadline_s is not None:
            kwargs["deadline_s"] = deadline_s

        with _scoped_process_env(roots, for_child=True):
            _check_resolved_roots(roots)
            outcome = await engage_runtime(resolved_id, str(roots.cwd_path), errand, **kwargs)
        return outcome


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


async def auxiliary_usage(session: Any) -> list[AuxiliaryUsageReceipt]:
    """Read the owning session's durable auxiliary receipts, once per request ID.

    Add these to ordinary assistant usage, not to a total from the request
    ledger (which already counts them). ``usage is None`` is unknown, not zero.
    ``journal_error`` identifies a live-only completion; after restart its
    durable start reads as unknown. An unreadable journal raises, not [].
    """
    from local_operator.research_evidence import read_receipts

    receipts = {row.request_id: row for row in await read_receipts(session.transcript)}
    conditioner = getattr(session, "_public_evidence", None)
    if conditioner is not None:
        receipts.update(conditioner.unpersisted_receipts)
    return list(receipts.values())


async def raw_public_evidence(session: Any, tool_call_id: str) -> str | None:
    """Recover the exact redacted tool text replaced by an accepted selection.

    This does not fetch again or bypass upstream pagination. None means no
    selected result was retained for this tool call.
    """
    from local_operator.research_evidence import read_original

    return await read_original(session.transcript, tool_call_id)


class SessionEventStream:
    """Async iterator over a session's ``AgentEvent`` stream.

    ``subscribe()`` is synchronous and returns an unsubscribe callable; this
    adapter bridges it to ``async for`` for callers that are themselves
    coroutines. Subscribe FIRST, prompt once — the exec order
    (``exec_mode``): events emitted before the subscription are gone, because
    the session's stream is not a replay log (the transcript is).

    The internal handler is synchronous and never raises: the dispatcher's
    contract is that a handler failure must not kill the session's emit, and a
    consumer's own errors belong to the consumer — this stream delivers events,
    it does not run user code. ``aclose()`` (or leaving the ``async with`` it
    supports) unsubscribes and ends any in-flight ``__anext__``; a stream left
    open until the session is disposed is simply released with it.

    The queue is unbounded on purpose: dropping events silently is the one
    thing an event stream must not do, and a consumer that stops consuming is
    the consumer's bug — with its remedy one ``aclose()`` away.
    """

    def __init__(self, session: Any) -> None:
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._unsubscribe: Callable[[], None] | None = session.subscribe(self._on_event)
        self._closed = False

    def _on_event(self, event: Any) -> None:
        # Synchronous by contract (EventHandler accepts sync handlers), and
        # defensive by contract: nothing a consumer does may surface here, and
        # nothing here may abort the session's dispatch.
        try:
            self._queue.put_nowait(event)
        except Exception:  # noqa: BLE001 — a stream must never kill the emitter
            pass

    def __aiter__(self) -> "SessionEventStream":
        return self

    async def __anext__(self) -> Any:
        event = await self._queue.get()
        if event is _STREAM_CLOSED:
            raise StopAsyncIteration
        return event

    def close(self) -> None:
        """Unsubscribe and end iteration; idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None
        self._queue.put_nowait(_STREAM_CLOSED)

    async def aclose(self) -> None:
        """``close()`` for ``async with`` bodies."""
        self.close()

    async def __aenter__(self) -> "SessionEventStream":
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        self.close()


def events(session: Any) -> SessionEventStream:
    """Subscribe to ``session`` and return the async iterator over its events.

    A function rather than a constructor call so the facade can keep its
    spelled surface (``from local_operator.sdk import events``) and so the
    adapter has one home; ``printable_event`` remains the JSON projection for
    line-oriented consumers — this adapter adds no second serialization.
    """
    return SessionEventStream(session)


# ---------------------------------------------------------------------------
# Verbose tracing — opt-in single-line diagnostics for SDK callers
# ---------------------------------------------------------------------------

#: Short call-id prefix length so logs stay compact while preserving uniqueness
#: past common ``call_`` / ``toolu_`` prefixes.
_TRACE_CALL_ID_LEN = 12
#: Per-string cap for tool argument values so large file writes/reads stay readable.
_TRACE_ARG_STRING_LIMIT = 160
#: Overall cap on serialized JSON arguments for wide dict/list payloads.
_TRACE_ARGS_JSON_LIMIT = 512
#: Snippet cap for tool output/errors, validation errors, and terminal errors.
_TRACE_SNIPPET_LIMIT = 160
#: Container depth cap and scrub budget so pathological payloads cannot stall
#: tracing. An incomplete input (e.g. a PEM missing its closing line) cannot
#: be scrubbed reliably, so the entire field is withheld beyond this budget.
_TRACE_CONTAINER_MAX_DEPTH = 6
_TRACE_REDACT_SCAN_LIMIT = 4096
#: Legacy env markers match anywhere in the name (e.g. DB_PASSWORD_FALLBACK).
#: Keep the length floor only for this broad match so short flags stay readable.
_TRACE_SECRET_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "AUTHORIZATION")
_TRACE_SECRET_MIN_LEN = 8


def _env_secret_values() -> list[str]:
    """Read fresh so credentials injected after SDK import are still scrubbed."""
    from local_operator.redaction_shapes import is_credential_name

    return [
        value
        for name, value in os.environ.items()
        if value
        and (
            is_credential_name(name)
            or (
                len(value) >= _TRACE_SECRET_MIN_LEN
                and any(marker in name.upper() for marker in _TRACE_SECRET_ENV_MARKERS)
            )
        )
    ]


def _redact_trace_text(text: str, env_secrets: list[str]) -> str:
    """Scrub known env secrets and credential shapes from ``text``.

    Imports ``local_operator.redaction_shapes`` function-locally (stdlib-only)
    to uphold ``sdk.py``'s import-cheap contract while reusing the repo's
    audited redaction table and multi-spelling value scrubber.
    """
    if not text:
        return text
    from local_operator.redaction_shapes import scrub_secrets

    return scrub_secrets(text, env_secrets)


def _printable_trace_text(text: str) -> str:
    # Escape terminal, bidi, and other nonprintable characters only AFTER
    # redaction has seen their original spelling.
    return "".join(char if char.isprintable() else ascii(char)[1:-1] for char in text)


def _truncate_text(text: str, limit: int) -> str:
    single_line = _printable_trace_text(" ".join(text.split()))
    if len(single_line) <= limit:
        return single_line
    return single_line[: limit - 3].rstrip() + "..."


def _redact_trace_field(text: str, env_secrets: list[str]) -> str:
    from local_operator.redaction_shapes import REDACTION_MARKER

    if len(text) > _TRACE_REDACT_SCAN_LIMIT:
        return REDACTION_MARKER
    return _redact_trace_text(text, env_secrets)


def _redact_and_truncate(text: str, limit: int, env_secrets: list[str]) -> str:
    return _truncate_text(_redact_trace_field(text, env_secrets), limit)


def _format_trace_args(args: Any, env_secrets: list[str]) -> str:
    from local_operator.redaction_shapes import REDACTION_MARKER, is_credential_name

    remaining = _TRACE_REDACT_SCAN_LIMIT

    def project(value: Any, depth: int = 0) -> Any:
        nonlocal remaining
        remaining -= len(value) + 1 if isinstance(value, str) else 1
        if remaining < 0 or depth > _TRACE_CONTAINER_MAX_DEPTH:
            raise ValueError("trace argument exceeds scrub budget")
        if isinstance(value, dict):
            return {
                project(key, depth + 1): (
                    REDACTION_MARKER
                    if isinstance(key, str) and is_credential_name(key)
                    else project(item, depth + 1)
                )
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [project(item, depth + 1) for item in value]
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        raise ValueError("trace argument is not JSON data")

    def clip(value: Any) -> Any:
        if isinstance(value, str):
            return _redact_and_truncate(value, _TRACE_ARG_STRING_LIMIT, env_secrets)
        if isinstance(value, list):
            return [clip(item) for item in value]
        if isinstance(value, dict):
            return {clip(key): clip(item) for key, item in value.items()}
        return value

    try:
        # Direct credential keys own their entire subtree. Run the shared
        # shape pass on complete JSON as well: e.g. a name/value pair needs
        # both siblings intact. Only then shorten individual display values.
        raw = json.dumps(project(args), ensure_ascii=False)
        if len(raw) > _TRACE_REDACT_SCAN_LIMIT:
            return REDACTION_MARKER
        scrubbed = json.loads(_redact_trace_text(raw, env_secrets))
    except (TypeError, ValueError):
        return REDACTION_MARKER
    return _truncate_text(json.dumps(clip(scrubbed), ensure_ascii=False), _TRACE_ARGS_JSON_LIMIT)


def _extract_tool_result_text(result: Any) -> str:
    """Read plain text from a ``ToolResult`` without serializing private fields."""
    if result is None:
        return ""
    # Real ToolResult.text joins all blocks eagerly; check the blocks before
    # making a copy of a result that cannot fit the scrub budget.
    content = getattr(result, "content", None)
    if isinstance(content, list):
        from local_operator.redaction_shapes import REDACTION_MARKER

        pieces: list[str] = []
        size = 0
        for block in content:
            block_text = getattr(block, "text", None)
            if isinstance(block_text, str) and block_text:
                size += len(block_text)
                if size > _TRACE_REDACT_SCAN_LIMIT:
                    return REDACTION_MARKER
                pieces.append(block_text)
        return "".join(pieces)
    text_attr = getattr(result, "text", None)
    return text_attr if isinstance(text_attr, str) else ""


def _trace_tool_label(event: Any, env_secrets: list[str]) -> str:
    tool_name = _redact_and_truncate(
        str(getattr(event, "tool_name", "") or "unknown"), _TRACE_SNIPPET_LIMIT, env_secrets
    )
    call_id = str(getattr(event, "tool_call_id", "") or "")
    scrubbed_id = _redact_trace_field(call_id, env_secrets)
    short_id = _printable_trace_text(" ".join(scrubbed_id.split()))[:_TRACE_CALL_ID_LEN]
    return f"{tool_name} ({short_id})" if short_id else tool_name


def format_event_trace(event: Any) -> str | None:
    """Format a supported ``AgentEvent`` into a single-line, redacted trace string.

    Returns ``None`` for events outside the concise diagnostic set
    (``tool_execution_start``, ``tool_execution_end``, ``output_validation``,
    ``turn_end``, ``agent_end``). Duck-typed on ``event.type`` so formatting
    neither imports ``harness.types`` nor invents a second event wire format.
    """
    event_type = getattr(event, "type", None)
    if event_type not in (
        "tool_execution_start",
        "tool_execution_end",
        "output_validation",
        "turn_end",
        "agent_end",
    ):
        return None

    env_secrets = _env_secret_values()

    if event_type == "tool_execution_start":
        label = _trace_tool_label(event, env_secrets)
        args_raw = getattr(event, "args", None)
        args_json = _format_trace_args({} if args_raw is None else args_raw, env_secrets)
        line = f"[tool:start] {label} {args_json}"

    elif event_type == "tool_execution_end":
        label = _trace_tool_label(event, env_secrets)
        result = getattr(event, "result", None)
        is_error = bool(getattr(event, "is_error", False) or getattr(result, "is_error", False))
        status = "error" if is_error else "returned"
        duration = getattr(event, "duration_s", None)
        if duration is None and result is not None:
            duration = getattr(result, "duration_s", None)
        dur_part = f" {duration:.3f}s" if isinstance(duration, (int, float)) else ""
        snippet_raw = _extract_tool_result_text(result)
        snippet = (
            _redact_and_truncate(snippet_raw, _TRACE_SNIPPET_LIMIT, env_secrets)
            if snippet_raw
            else ""
        )
        tail = f" | {snippet}" if snippet else ""
        line = f"[tool:end] {label} {status}{dur_part}{tail}"

    elif event_type == "output_validation":
        fmt = str(getattr(event, "format", "") or "")
        attempt = getattr(event, "attempt", 1)
        max_attempts = getattr(event, "max_attempts", 1)
        ok = bool(getattr(event, "ok", False))
        exhausted = bool(getattr(event, "exhausted", False))
        status = "ok" if ok else ("exhausted" if exhausted else "retry")
        error_raw = str(getattr(event, "error", "") or "")
        parts = ["[output_validation]"]
        if fmt:
            parts.append(_redact_and_truncate(fmt, _TRACE_SNIPPET_LIMIT, env_secrets))
        parts.append(f"attempt={attempt}/{max_attempts}")
        parts.append(f"status={status}")
        if error_raw:
            err_text = _redact_and_truncate(error_raw, _TRACE_SNIPPET_LIMIT, env_secrets)
            parts.append(f"error={err_text}")
        line = " ".join(parts)

    elif event_type == "turn_end":
        message = getattr(event, "message", None)
        usage = getattr(message, "usage", None) if message is not None else None
        parts = ["[turn:end]"]
        model_id = (
            (getattr(usage, "model_id", None) if usage is not None else None)
            or (getattr(message, "model_id", None) if message is not None else None)
            or (getattr(message, "model", None) if message is not None else None)
        )
        if model_id:
            parts.append(
                f"model={_redact_and_truncate(str(model_id), _TRACE_SNIPPET_LIMIT, env_secrets)}"
            )
        if usage is not None:
            in_tok = getattr(usage, "input_tokens", 0)
            cache_read = getattr(usage, "cache_read_tokens", 0)
            out_tok = getattr(usage, "output_tokens", 0)
            parts.append(f"in={in_tok} cache_read={cache_read} out={out_tok}")
            usd_cost = getattr(usage, "usd_cost", None)
            est_cost = getattr(usage, "estimated_usd_cost", None)
            if isinstance(usd_cost, (int, float)):
                parts.append(f"cost=${usd_cost:.4f}")
            elif isinstance(est_cost, (int, float)):
                parts.append(f"cost=~${est_cost:.4f}")
        line = " ".join(parts)

    else:  # agent_end
        aborted = bool(getattr(event, "aborted", False))
        error_raw = str(getattr(event, "error", "") or "")
        failing_model = str(getattr(event, "failing_model", "") or "")
        cut_off = str(getattr(event, "cut_off", "") or "")
        if error_raw:
            status = "aborted error" if aborted else "error"
            safe_model = _redact_and_truncate(failing_model, _TRACE_SNIPPET_LIMIT, env_secrets)
            model_part = f" model={safe_model}" if safe_model else ""
            err_text = _redact_and_truncate(error_raw, _TRACE_SNIPPET_LIMIT, env_secrets)
            line = f"[agent:end] {status}{model_part} | {err_text}"
        elif aborted:
            tail = (
                f" | {_redact_and_truncate(cut_off, _TRACE_SNIPPET_LIMIT, env_secrets)}"
                if cut_off
                else ""
            )
            line = f"[agent:end] aborted{tail}"
        else:
            tail = (
                f" | {_redact_and_truncate(cut_off, _TRACE_SNIPPET_LIMIT, env_secrets)}"
                if cut_off
                else ""
            )
            line = f"[agent:end] completed{tail}"

    # Final safety sweep guarantees single-line, redacted output even if a
    # secret spans formatted fields.
    return _printable_trace_text(" ".join(_redact_trace_text(line, env_secrets).splitlines()))


def trace_events(
    session: Any,
    *,
    logger: logging.Logger | None = None,
    stream: "TextIO | None" = None,
) -> Callable[[], None]:
    """Subscribe a concise, secret-redacted verbose trace handler to ``session``.

    When neither ``logger`` nor ``stream`` is provided, logs ``INFO`` records
    to ``logging.getLogger("local_operator.sdk")``. Passing ``stream`` alone
    writes lines only to that stream (no duplicate logger output); passing both
    writes to both. Returns an idempotent unsubscribe callable.

    Defensive by contract (matching :class:`SessionEventStream`): a sink or
    formatting error never escapes to abort the session's event dispatch.
    """
    target_logger = (
        logger if logger is not None else (logging.getLogger(__name__) if stream is None else None)
    )

    def _on_event(event: Any) -> None:
        try:
            if (
                stream is None
                and target_logger is not None
                and not target_logger.isEnabledFor(logging.INFO)
            ):
                return
            line = format_event_trace(event)
            if line is None:
                return
            if target_logger is not None:
                target_logger.info("%s", line)
            if stream is not None:
                stream.write(line + "\n")
                flush = getattr(stream, "flush", None)
                if callable(flush):
                    flush()
        except Exception:  # noqa: BLE001 — tracing must never break session dispatch
            pass

    # The attached viewer gives its first regular consumer sole ownership of
    # the replay buffer. Tracing must not take that consumer's place.
    observe: Callable[[Callable[[Any], None]], Callable[[], None]] | None = getattr(
        session, "_observe_events", None
    )
    raw_unsub: Callable[[], None] | None = (
        observe(_on_event) if callable(observe) else session.subscribe(_on_event)
    )
    unsubscribed = False

    def _unsubscribe() -> None:
        nonlocal unsubscribed, raw_unsub
        if unsubscribed:
            return
        unsubscribed = True
        if raw_unsub is not None:
            raw_unsub()
            raw_unsub = None

    return _unsubscribe
