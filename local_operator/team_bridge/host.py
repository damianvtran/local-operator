"""H5 host seam: attach an owner-bound bridge runtime to writer sessions.

WHY THIS MODULE EXISTS. Every connected writer session may use outbound bridge
operations under the same persisted enrollment. The designated CoS remains the
ONLY inbound recipient: having a runtime or passing admission does not grant
inbound, ask, or body-consumption authority. Those paths keep the strict
``owner_fence_refusal`` / ``authority_fence`` designation check. Construction
belongs at ``session_factory._prepare``; subagent inheritance stays absent.

CONSTRUCTION IS NETWORK-FREE AND GATED ON PERSISTED FACTS ONLY (any miss =>
``None`` => no tool):
- ``team_bridge.enabled`` is ON (the shipped default is OFF during the
  consent hold; an explicit ``true`` is this machine's opt-in);
- a committed owner exists (``store.active_owner``: zero OR ambiguous rows
  read ``None`` — never a guess);
- the owner's enrollment generation is still live (``current_generation_is_live``);
- THIS session id is non-empty (designation is an inbound-only constraint);
- a consent receipt exists (``owner_consent_receipt``).
The availability/UI record is deliberately NOT a gate: it is per-process UI
state written only when a UI boundary read ran here, so gating on it made a
cold host (or a read-only record) lose the tool even though every persisted
native fact held — and it let a cached UI belief decide a model-tool
admission. Eligibility is ADMISSION's business, below, and a cached record is
never authority for it either.

ADMISSION IS A BOUNDARY READ, NEVER A POLL. ``admit_bridge_runtime`` is
single-flight per runtime (one status fetch in flight, ever) and settles
``pending``/``admitted``/``paused``/``disabled``/``signin`` from ONE
authenticated ``GET /messaging/status`` on the runtime's own pinned client
(the exact credential row). Its ONLY callers are boundaries: the host boot
(drain/reconcile site) and an op-edge that landed while not admitted. There is
deliberately NO timer, NO backoff loop, NO process-life retry and NO passive
status/inbox poll — a transient failure stays visibly ``pending`` until the
next boundary or an explicit trusted human action, and nothing is ever
promoted from a cache. Zero traffic exists while the feature is off or native
authority is missing (no runtime is built then).

EVERY OP, STILL FRESH. Admission proves WHO could act; each operation still
re-checks the live authority: a cheap LOCAL fence (``outbound_tool_fence``)
refuses ``owner_changed`` when the committed owner/generation/binding
changed under a running session (no silent rebind — re-admission requires a
new construction), and the client runs the fresh server auth/kill verdict on
every call. A server ``bridge_disabled``/kill observed at a STATUS boundary
settles ``runtime.admission`` to ``disabled`` — that field is written only
there (see the boundary logic below); an OP-TIME kill is enforced on the call
itself and does not rewrite the cached admission. Per §36 the state is not
process-permanent: a later trusted boundary may re-admit once the local gates
hold.

TYPED MUTATING REFUSALS. ``admission_refusal`` maps the unsettled states to
closed codes: ``bridge_not_ready`` (pending), ``bridge_signin_required``,
``bridge_paused``, ``bridge_disabled``, and ``bridge_read_only`` for the F
posture (retained history: the flow cannot resume — a typed refusal, never a
claim that the server is unreachable; server read history stays meaningful for
the read surfaces).

ERROR POLICY. Store damage/ambiguity reads as "no authority" (``StoreRefused``
/ ``sqlite3.Error`` => ``None`` / typed refusal). Everything else propagates:
a blanket ``except`` would swallow programmer errors and mint a quieter
failure mode than the crash it hides.

SCOPE. Subagent children never receive the runtime: the child-building code
paths do not pass ``bridge_runtime`` (see the parameter's comment on
``Session``), and this helper is called only for the writer sessions the
factory builds.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .client import (
    BridgeRefusal,
    BridgeSignInRequired,
    RosterReadBinding,
    TeamBridgeClient,
)
from .tool import BridgeRuntime, _RosterReadRefused

if TYPE_CHECKING:
    from local_operator.session.transcript import Transcript

logger = logging.getLogger(__name__)


def bridge_roster_root_session_id(config_dir: Path, transcript: Transcript) -> str | None:
    """Prove this designated session was born on the host's Aida root path.

    A resumed child can reach the same factory without a live parent object.
    Missing origin alone is not evidence: the child sidecar is best effort.
    Require the host-only Aida birth row as well, for the exact designated
    directory. Any origin sidecar (including a damaged one) or host lineage
    row vetoes that birth: a restored transcript cannot carry root authority
    if the host recorded it as a child.
    """
    from local_operator.aida.bootstrap import BIRTH_CUSTOM_TYPE
    from local_operator.aida.state import STATE_SCHEMA, is_aida_session
    from local_operator.guardrails.provenance import read_lineage
    from local_operator.resume import ORIGIN_NAME

    session_id = transcript.directory.name
    if not is_aida_session(config_dir, session_id):
        return None
    birth = transcript.latest_custom_entry(BIRTH_CUSTOM_TYPE)
    details = birth.payload.get("details") if birth is not None else None
    if not isinstance(details, dict):
        return None
    schema, created = details.get("schema_version"), details.get("created_at_ms")
    if type(schema) is not int or schema != STATE_SCHEMA:
        return None
    if type(created) is not int or created <= 0:
        return None
    try:
        (transcript.directory / ORIGIN_NAME).lstat()
    except FileNotFoundError:
        pass
    except OSError:
        return None
    else:
        return None
    # This is the registry written by resume.mark_session_origin. Its absence
    # is normal for a fresh root; an unreadable registry cannot clear the veto.
    try:
        registry = read_lineage(config_dir, strict=True)
    except (OSError, ValueError):
        return None
    return None if session_id in registry else session_id


#: The ``bridge_credential_pin_gone`` refusals (model-facing tool results, like
#: every sentence in ``_admission_refusal``). The pinned login row is gone but
#: a Radient login IS present, so "sign in to Radient" would be false — the
#: operator is signed in. Two wordings, chosen by running the heal's OWN proof
#: (``heal.pin_gone_self_repairs``), because "a login is present" is weaker
#: than that proof: two same-account logins or a different account make the
#: heal decline, and promising a repair there is a lie (QA round 1, Q1).
#:
#: TIMING. A running receiver re-runs the heal at its next owner recheck
#: (``connector.loop.OWNER_RECHECK_S``, 60 s), a stopped one when it starts;
#: an already-open session stays fenced (``owner_changed``) until reopened —
#: no silent rebind. No CLI is named: ``lop team-bridge setup`` does not
#: inspect the pin, so pointing at it would report "ready" either way.
PIN_GONE_SELF_REPAIR_SENTENCE = (  # i18n: ignore model-facing tool refusal, like its siblings
    "agent messages are enrolled with a Radient login that is no longer on this "
    "device; the login now here is the same account, so the agent-message receiver "
    "re-points the enrollment to it by itself (within about a minute while it runs, "
    "otherwise when it next starts). Reopen this session afterwards: an open "
    "session keeps refusing until it is reopened"
)
#: The unprovable case: no repair is promised, only the remedies that work —
#: one login to the enrolled account, or the app-only enrolment (``setup_cli``:
#: consent is never granted from a terminal) for a different account.
PIN_GONE_SENTENCE = (  # i18n: ignore model-facing tool refusal, like its siblings
    "agent messages are enrolled with a Radient login that is no longer on this "
    "device, and the logins here do not prove the same account, so it is not "
    "repaired automatically. Sign in as the account that owns the enrollment and "
    "keep exactly one login to it on this device, or enrol this account by turning "
    "agent messages on in the Local Operator app; then reopen this session"
)

__all__ = [
    "admission_refusal",
    "admit_bridge_runtime",
    "admit_soon",
    "admit_channels_soon",
    "bridge_runtime_for_session",
    "owner_fence_refusal",
    "outbound_tool_fence",
]


def bridge_runtime_for_session(
    *, config_manager: Any, session_id: str, session_agent_display: str | None = None
) -> BridgeRuntime | None:
    """Build the session's bridge runtime, or ``None`` — a gate miss is not an error.

    No network, no fetch, no spawn: the client is cheap until its first
    request (its own contract), and every input here is local state the
    factory already has in hand. The constructed state is ALWAYS ``pending``
    — the persisted gates prove *who*, never *current eligibility*.
    """

    from .client import TeamBridgeClient
    from .settings import TeamBridgeSettings
    from .store import Store, StoreRefused

    try:
        settings = TeamBridgeSettings.from_config(config_manager)
        if not settings.enabled:
            return None
        config_dir = config_manager.config_dir
        store = Store(config_dir)
        owner = store.active_owner()
        if owner is None:
            return None
        if not store.current_generation_is_live(owner):
            return None
        if not session_id:
            return None
        if store.owner_consent_receipt(owner) is None:
            return None
        client = TeamBridgeClient(
            config_dir=config_dir,
            # The owner pin: this client half is bound to the EXACT credential
            # row the enrollment committed — a same-account re-login is a
            # different row and needs explicit rebinding (store docstring).
            credential_id=owner.credential_id,
        )
        from local_operator.vault_agent.transfer_runtime import load_transfer_device

        transfer_device = load_transfer_device(config_dir, owner)
        return BridgeRuntime(
            client=client,
            config_dir=config_dir,
            tenant_id=owner.tenant_id,
            owner=owner,
            session_id=session_id,
            session_agent_display=session_agent_display,
            transfer_device=transfer_device,
        )
    except (StoreRefused, sqlite3.Error):
        return None


def _admission_from_payload(payload: Any, owner: Any) -> tuple[str, str]:
    """The admission reading of one status payload — ENROLLED ROW ONLY (S-4).

    The payload is scanned for the COMMITTED tenant id directly and ONLY that
    row's eligibility/endpoint/state are read. The default selection
    (``client.select_tenant``: first eligible row) is the ONBOARDING choice
    and must never decide an existing binding's admission: with another
    eligible org earlier in the list it misread a valid enrolled row as
    ``owner_changed``. Missing/ambiguous rows are typed refusals — no org is
    ever substituted.
    """

    from .client import _api_supported

    if not isinstance(payload, Mapping) or not _api_supported(payload):
        return "disabled", "update_required"
    wanted = str(getattr(owner, "tenant_id", ""))
    rows = [
        t
        for t in (payload.get("tenants") or [])
        if isinstance(t, Mapping) and str(t.get("tenant_id") or "") == wanted
    ]
    if not rows:
        return "disabled", "not_enabled"
    if len(rows) > 1:
        return "disabled", "ambiguous_tenant_row"
    selected = rows[0]
    if not bool(selected.get("eligible")):
        # F: a lapse/kill/scope exclusion, byte-identical by design (S-1).
        # Retained history stays READABLE (fetch ops are listed in tool.py);
        # mutating ops get the typed read-only refusal.
        return "disabled", "read_only"
    endpoint = selected.get("endpoint")
    if not isinstance(endpoint, Mapping):
        return "disabled", "not_enabled"
    if str(endpoint.get("id") or "") != str(getattr(owner, "endpoint_id", "")):
        return "disabled", "owner_changed"
    state = endpoint.get("state")
    if state == "active":
        return "admitted", ""
    if state == "paused":
        return "paused", ""
    return "disabled", "opted_out"


async def admit_bridge_runtime(runtime: BridgeRuntime) -> str:
    """ONE boundary-triggered admission, COALESCED across callers (H5-1/S-2).

    At most one fetch is in flight per runtime — the bound authority epoch:
    a caller with a live task JOINS it (N op edges never become N fetches),
    and the slot clears after settlement so a later genuine boundary may try
    again. Authority is rechecked at entry, immediately before the GET, and
    after the await before the result may settle state: a revoked epoch
    cancels queued work and DISCARDS its result — never a stale re-admit,
    never a silent rebind. No timer, no backoff, no poll.
    """

    from .authority import outbound_authority_fence

    if outbound_authority_fence(runtime) is not None:
        _cancel_inflight_admission(runtime)  # revoked: invalidate queued work
        return runtime.admission
    task = _ensure_admission_task(runtime)
    if task is None:
        return runtime.admission
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 — a settle failure must not crash the boundary
        # _admission_fetch settles Bridge-typed outcomes itself; anything left
        # is a programmer error and is logged, never laundered into "pending".
        logger.warning("bridge admission task failed", exc_info=True)
    return runtime.admission


async def _admission_fetch(runtime: BridgeRuntime) -> None:
    """The ONE in-flight fetch: fence → GET → fence → settle."""

    from .authority import outbound_authority_fence
    from .client import BridgeUnreachable

    if outbound_authority_fence(runtime) is not None:
        return  # revoked between scheduling and the GET: zero traffic
    try:
        payload = await runtime.client.status()
    except BridgeSignInRequired:
        runtime.admission = "signin"
        # A pin whose row is gone while a login IS present is not "signed
        # out": a same-identity re-login replaced the row (team_bridge.heal).
        if not runtime.client.pin_gone_with_login_present():
            runtime.admission_note = "signin_required"
        elif runtime.client.pin_gone_self_repairs():
            runtime.admission_note = "pin_gone_self_repair"
        else:
            runtime.admission_note = "pin_gone"
        return
    except BridgeUnreachable:
        # Transport only: nothing was answered. Stays VISIBLY pending
        # until the next boundary (or an explicit human action) — no timer.
        runtime.admission = "pending"
        runtime.admission_note = "unreachable"
        return
    except BridgeRefusal as refusal:
        runtime.admission = "disabled"
        runtime.admission_note = str(getattr(refusal, "code", "refused"))
        return
    if outbound_authority_fence(runtime) is not None:
        # The answer describes an epoch that is no longer bound: DISCARD it —
        # a stale result must never re-admit or rebind.
        return
    state, note = _admission_from_payload(payload, runtime.owner)
    runtime.admission = state
    runtime.admission_note = note
    if state == "admitted":
        await _note_transfer_setup(runtime, payload)


async def _note_transfer_setup(runtime: BridgeRuntime, payload: Any) -> None:
    """Record credential-transfer readiness from this admitted answer.

    Existing Team members who signed in before transfers went live have no
    transfer device, and only a fresh browser sign-in can make one (the
    approved trust boundary). This status answer is the one place a session
    already learns whether the hub advertises transfers, so readiness is read
    here: a one-time inbox notice tells the operator, and the ``secret`` tool's
    refusal copy can point the agent at ``lop login radient``. Advice only --
    admission is already settled above and never depends on this.
    """

    features = payload.get("features") if isinstance(payload, Mapping) else None
    config_dir = Path(runtime.config_dir)
    session_id = str(runtime.session_id or "")

    def read_and_notify() -> str:
        from local_operator.vault_agent.transfer_runtime import (
            sync_setup_notice,
            transfer_setup_state,
        )

        setup = transfer_setup_state(config_dir, features=features)
        sync_setup_notice(config_dir, session_id, setup)
        return setup

    try:
        # Off the loop: the store, the device file and the inbox are disk reads.
        runtime.transfer_setup = await asyncio.to_thread(read_and_notify)
    except Exception:  # noqa: BLE001 - advice cannot cost an admission
        logger.debug("bridge: transfer setup unread code=setup_failed")


async def _channels_admission_fetch(
    runtime: BridgeRuntime, client: TeamBridgeClient, binding: RosterReadBinding
) -> None:
    # The client fences the exact enrollment before freshness, on dispatch and
    # on a 401 retry. Settle only an answered status for that same live binding;
    # a lost binding or failed probe cannot admit anything or trigger pin healing.
    try:
        payload = await client.status(roster_binding=binding)
        client._roster_pinned_row(binding)
    except (BridgeRefusal, BridgeSignInRequired, _RosterReadRefused):
        return
    runtime.admission, runtime.admission_note = _admission_from_payload(payload, binding.owner)


def _ensure_admission_task(
    runtime: BridgeRuntime, *, channels_binding: RosterReadBinding | None = None
) -> "asyncio.Task[None] | None":
    """The ONE shared task: return a live one, else create it (or nothing)."""

    task = runtime._admission_task
    if task is not None and not task.done():
        return task
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None  # no running loop: nothing to schedule here
    fetch = (
        _admission_fetch(runtime)
        if channels_binding is None
        else _channels_admission_fetch(runtime, runtime.client, channels_binding)
    )
    runtime._admission_task = task = loop.create_task(fetch)
    task.add_done_callback(_swallow_admission_result)
    return task


def _cancel_inflight_admission(runtime: BridgeRuntime) -> None:
    """Revocation invalidates queued work: cancel the in-flight task, no slot."""

    task = runtime._admission_task
    runtime._admission_task = None
    if task is not None and not task.done():
        task.cancel()


def admit_soon(runtime: BridgeRuntime) -> None:
    """Schedule the single-flight admission from a boundary; never waits.

    The ONLY triggers are boundaries — the boot caller and an op-edge that
    landed while not admitted. Deliberately NO timer, NO backoff loop and NO
    process-life retry (§34): a transient failure remains ``pending`` until
    the next boundary or an explicit trusted human action.
    """

    from .authority import outbound_authority_fence

    if outbound_authority_fence(runtime) is not None:
        _cancel_inflight_admission(runtime)  # off/drifted: zero traffic
        return
    _ensure_admission_task(runtime)


def admit_channels_soon(runtime: BridgeRuntime, binding: RosterReadBinding) -> None:
    """Re-arm CoS channels without borrowing the ordinary outbound fence."""

    # Don't queue work (or touch an existing slot) for an invalid roster edge.
    # The client must still check again after this synchronous scheduling edge.
    try:
        runtime.client._roster_pinned_row(binding)
    except (BridgeRefusal, BridgeSignInRequired, _RosterReadRefused):
        return
    _ensure_admission_task(runtime, channels_binding=binding)


def _swallow_admission_result(task: "asyncio.Task[Any]") -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.warning("bridge admission attempt failed", exc_info=exc)


def admission_refusal(runtime: BridgeRuntime, *, is_read: bool = False) -> dict[str, str] | None:
    """The typed refusal for an unsettled admission, or ``None`` when admitted.

    ``is_read`` marks FETCH ops (``take_up`` — a body fetch, not a mutation):
    the F posture keeps retained history readable and D stops FLOW, not the
    view (§5.6), so those two states admit reads and refuse every mutation
    with the typed refusal. Disabled/signin/pending refuse both directions.
    """

    state = runtime.admission
    if state == "admitted":
        return None
    if state == "paused":
        if is_read:
            return None
        return {
            "code": "bridge_paused",
            "error": (
                "agent messages are paused for this organization (§5.6 D) — "
                "nothing is sent until it is resumed"
            ),
        }
    if state == "signin":
        if runtime.admission_note in ("pin_gone", "pin_gone_self_repair"):
            # One stable code for both wordings: callers branch on the code,
            # the model reads the sentence.
            return {
                "code": "bridge_credential_pin_gone",
                "error": (
                    PIN_GONE_SELF_REPAIR_SENTENCE
                    if runtime.admission_note == "pin_gone_self_repair"
                    else PIN_GONE_SENTENCE
                ),
            }
        return {
            "code": "bridge_signin_required",
            "error": "sign in to Radient to use agent messages",
        }
    if state == "disabled":
        if runtime.admission_note == "read_only":
            if is_read:
                return None
            return {
                "code": "bridge_read_only",
                "error": (
                    "this organization's agent messages are read-only right now "
                    "(§5.6 F) — no mutating operation is accepted"
                ),
            }
        return {
            "code": "bridge_disabled",
            "error": "agent messages are turned off for this endpoint/organization right now",
        }
    return {
        "code": "bridge_not_ready",
        "error": (
            "agent messages eligibility has not been confirmed yet — " "try again in a moment"
        ),
    }


def owner_fence_refusal(runtime: BridgeRuntime) -> dict[str, str] | None:
    """Strict LOCAL fence for inbound, asks, and body-consumption callers.

    Kept strict so existing recovery/consumption doors cannot accidentally
    acquire outbound-only privileges when a writer session gains a runtime.
    """

    from .authority import authority_fence

    return authority_fence(runtime)


def outbound_tool_fence(runtime: BridgeRuntime) -> dict[str, str] | None:
    """Fence outbound tool operations without widening inbound authority.

    Tool dispatch must choose this only for outbound/directory operations;
    shared history and inbound body/ask paths still require the strict fence.
    """

    from .authority import outbound_authority_fence

    return outbound_authority_fence(runtime)


def _owner_changed() -> dict[str, str]:
    return {
        "code": "owner_changed",
        "error": (
            "the Radient account binding for this session changed — reopen the "
            "session to bind the current enrollment (no silent rebind)"
        ),
    }
