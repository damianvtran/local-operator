"""Aida's desktop surface: her state, and the five verbs that move it.

The frozen contract (design §4), which both repos were written against:

    GET  /v1/desktop/aida
        200 { enabled, session_id, paused, greeted, name,
              greeting: {state, surface, requested_at, armed_at, delivered_at},
              first_run_pending, operator: {name, email, source} | null }
    POST /v1/desktop/aida   body {"op": open|pause|resume|greet|status}
        200 { session_id, paused, greeted, greeting_state }
        409 when disabled (``aida_disabled``)

``name`` is her configured display name (``aida.name``, default "Aida"): the
renderer labels her row with it, and it is read live on every GET, so a rename
landed anywhere (``/aida rename``, renaming her conversation, a /settings edit)
changes what every renderer shows with no restart. ADDITIVE to the frozen
shape — a client written before it ignores the field and defaults to "Aida"
(the UI's ``aida.data?.name ?? "Aida"``), so the freeze holds.

``greeting``/``first_run_pending``/``operator`` (first-run onboarding, Lane B)
and ``greeting_state`` on the op shape are additive the same way. ``greeted``
now means DELIVERED (it used to flip at arm time); ``greet`` is the ATTENDED
request — it is the only way the desktop can start the greeting, and a headless
runtime never can (``aida/onboarding.py``'s state machine).

``GET`` never creates: ``session_id`` is ``null`` until something ensures her
(``open``/``greet``, the TUI's ``/aida``, either boot hook). ``open`` and
``greet`` ensure the session; ``greet`` is idempotent through the
``onboarding.json`` ledger; ``pause``/``resume`` flip ``aida.cadence.paused``
and the supervisor's hold marker.

WHY EVERY OP IS AVAILABLE WITH NO LIVE RUNTIME. Nothing here writes session or
wake files directly: each op delegates to ``local_operator.aida``, whose writers
already own the one-writer invariants (``ensure_session`` for her session;
``proactive`` for the cadence, its holds and the escalation budget;
``onboarding.greet`` for the greeting). With no runtime open, those writers use
``wakes/arm.py`` — the documented external arm path, transcript first, install
hook last — and with a runtime open they refuse the file write and the live
session reconciles through the config watcher instead. A route that wrote files
itself would be the second writer this subsystem keeps removing.

WHY 409 RATHER THAN A SILENT 200 FOR DISABLED. ``aida.enabled = false`` (or
``LOCAL_OPERATOR_NO_AIDA``) is a supported steady state, and the UI reads
``GET`` first — a disabled install answers ``enabled: false`` and the renderer
hides the row. The 409 is for the OTHER ordering: a client that cached a
previous ``true``, or that raced the switch, must be told its op did not run
rather than receive a session id that will never exist. The code is part of the
contract because a renderer can only tell "disabled" from "your request was
malformed" by the code, not the sentence.

WHY A HELD STORE LOCK IS A 409 WITH A CODE, NOT A 500 — AND NOT A 200 EITHER.
``pause``/``resume`` take the aida store lock as their first act
(``aida.state.locked``), so a peer that holds it for the whole wait REFUSES the
op with ``WakeLockBusy`` — the lock module's own documented answer for that case,
retryable, and normal on a seam with several attended writers. The refusal used
to escape this module as a 500 (QA-O1), and a 200 receipt does not work either:
the desktop client reads only ``envelope.result`` on a 2xx
(``local-operator-ui``'s ``desktop-api.ts::desktopResult``), so a 200 would paint
the ACTION's success copy while nothing ran and no ``held`` owner was coming.
It answers the shape this module already refuses with: **409 plus a declared
``code``** (``aida_store_busy``) and the SAME pinned ``message`` the TUI's
``/aida`` handler renders for the identical refusal — the client classifies a
409 by that code rather than by status (``desktopRefusalCodeForStatus`` refuses
to read a 409 as a plane refusal), and renders the backend's authored sentence
as an error toast. The two surfaces and the sentence are pinned together by
``tests/unit/server/test_desktop_aida.py``. A genuine failure from the op still
surfaces as it did: this converts the lock refusal only, never a defect.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from local_operator.i18n.keys import wire_errors_desktop as _wd
from local_operator.server.desktop import require_desktop
from local_operator.server.models.schemas import CRUDResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Aida"], dependencies=[Depends(require_desktop)])

#: The five verbs the frozen contract names. A ``Literal`` rather than a free
#: string so an unknown op is a 422 from FastAPI's own validation (the shape
#: this file never has to invent sentences for) and the generated schema
#: publishes the vocabulary to the renderer.
AidaOpName = Literal["open", "pause", "resume", "greet", "status"]


class AidaOp(BaseModel):
    """The POST body. ``extra="forbid"`` so a misspelled field is a 422 rather
    than a silently ignored no-op — the same rule the wake bodies use."""

    model_config = {"extra": "forbid"}

    op: AidaOpName


class AidaState(BaseModel):
    """GET's answer: the full state, including the enable bit the discovery
    loop reads to decide whether to render anything at all."""

    enabled: bool
    session_id: str | None = None
    paused: bool
    greeted: bool
    #: Her configured display name (``aida.name``; see the module docstring).
    #: A plain string with no null state: the config layer's reader always
    #: answers SOMETHING (the default stands in for unset/invalid), so a
    #: renderer never needs a fallback branch — the field is exactly what the
    #: surfaces should say.
    name: str
    #: The greeting ledger (``onboarding.greeting_record``): ``state`` is one of
    #: owed / requested / armed / delivered / skipped, plus the surface that
    #: requested it and the three stamps. ADDITIVE, like ``name``: ``greeted``
    #: stays and now means "delivered". The renderer needs the distinction —
    #: requested/armed means "open her conversation, she is about to speak",
    #: which a boolean cannot say.
    greeting: dict[str, Any] = {}
    #: Whether this install is still owed the first-run experience (no human
    #: conversations besides hers, a provider resolves, greeting not settled).
    #: The desktop's onboarding ``finish()`` reads it to decide between
    #: ``greet`` + her conversation and a plain ``/chat``.
    first_run_pending: bool = False
    #: Who the operator is, when the install knows it WITHOUT asking: the
    #: Radient sign-in's ``id_token`` claims (``{"name", "email", "source":
    #: "radient"}``), else ``null`` — in which case she asks for it herself.
    operator: dict[str, str] | None = None
    #: The greeting ledger's STATE WORD, mirrored onto the READ (``owed`` /
    #: ``requested`` / ``armed`` / ``delivered`` / ``skipped``). ADDITIVE. The
    #: read already carries the whole ``greeting`` record, but a renderer that
    #: has to promise "she will say hello first" on the step BEFORE the press
    #: needs the same word the POST answers with, without walking a nested
    #: object to find it — and ``greeted`` alone cannot say it: a pending
    #: greeting and one that will never come are both ``false`` there.
    greeting_state: str = "owed"
    #: The live-owner flag (see ``AidaOpState.held``), present on the READ so the
    #: two shapes carry one field set and a client binding them shares a
    #: decoder. A GET performs no operation, so a live owner is simply acting on
    #: the next POST — false here means "no operation is being carried by
    #: someone else right now", which is exactly the fact it reports.
    held: bool = False


class AidaOpState(BaseModel):
    """Every successful POST's answer — WITHOUT ``enabled``.

    The freeze (design §4) spells the two shapes separately and the difference
    is load-bearing: a POST is only reachable when the feature is enabled (a
    disabled backend answers 409 ``aida_disabled``), so an ``enabled`` field on
    this answer can never be ``false`` and only invites a client to branch on a
    constant. GET keeps it, because GET is the call a client makes BEFORE it
    knows whether the feature is there at all.
    """

    session_id: str | None = None
    paused: bool
    greeted: bool
    #: The greeting ledger's state word (see ``AidaState.greeting``). ADDITIVE
    #: to the frozen op shape: a ``greet`` answers ``requested``/``armed`` when
    #: she is about to speak, ``delivered``/``skipped`` when she never will
    #: again — what the desktop needs to decide whether to navigate to her.
    greeting_state: str = "owed"
    #: Whether a LIVE session on this machine owns her rows, so this call\'s
    #: effect is carried out by that owner rather than here: the greeting will
    #: arrive in the other window, the pause lands on its next tick, the resume
    #: arms there. ADDITIVE, and deliberately one field across all three ops —
    #: a client that had to read this out of the message prose could only
    #: branch on our wording. ``held`` is a fact about WHO acts next, not an
    #: error: every answer carrying it is a 200 and the operation is in effect.
    held: bool = False


def _config_dir(request: Request):
    return request.app.state.config_manager.config_dir


def _refuse_disabled(op: str, name: str) -> HTTPException:
    return HTTPException(
        409,
        _wd.aida_disabled(name=name, op=repr(op)).envelope(code="aida_disabled"),
    )


def _state(root: Any) -> AidaState:
    from local_operator.aida import enabled, naming, onboarding, proactive
    from local_operator.aida import state as aida_state

    policy = proactive.policy(root)
    return AidaState(
        enabled=enabled(root),
        session_id=aida_state.session_id_of(root),
        paused=policy.paused,
        greeted=onboarding.greeted_at(root) is not None,
        # Read live (never raises; the default stands in for unset/invalid),
        # so a rename needs no invalidation step on this side.
        name=naming.display_name(root),
        greeting=onboarding.greeting_record(root),
        first_run_pending=onboarding.first_run_pending(root),
        operator=_operator(root),
        # The read carries the same word the POST answers with: the desktop's
        # step 3 promises "she will say hello first" BEFORE the press, and it
        # reads this document to decide.
        greeting_state=onboarding.greeting_state(root),
    )


def _operator(root: Any) -> dict[str, str] | None:
    from local_operator.aida import onboarding

    identity = onboarding.radient_identity(root)
    if not identity:
        return None
    return {
        "name": identity.get("name", ""),
        "email": identity.get("email", ""),
        "source": "radient",
    }


def _reply(state: AidaState, message: str) -> CRUDResponse[AidaState]:
    return CRUDResponse(status=200, message=message, result=state)


def _op_reply(state: AidaState, message: str, *, held: bool = False) -> CRUDResponse[AidaOpState]:
    """A POST's answer, in the frozen op shape (no ``enabled``; see `AidaOpState`)."""
    return CRUDResponse(
        status=200,
        message=message,
        result=AidaOpState(
            session_id=state.session_id,
            paused=state.paused,
            greeted=state.greeted,
            greeting_state=str(state.greeting.get("state") or "owed"),
            held=held,
        ),
    )


def _refuse_lock(verb: str, name: str, exc: BaseException) -> HTTPException:
    """A store-lock refusal as the desktop's DECLARED refusal: 409 plus a code.

    The op did not run: a peer held the aida store lock for the whole wait, so
    ``locked`` raised before anything was unpaused or cancelled. That refusal is
    retryable and normal on this seam, and it is answered the way this module's
    other refusals are (``_refuse_disabled``): a 409 whose ``code`` is the
    category and whose ``message`` is the authority's own sentence. NOT a 200
    receipt — the desktop client reads only ``envelope.result`` on a 2xx
    (``local-operator-ui``'s ``desktop-api.ts::desktopResult``) and would paint
    the ACTION's success copy while nothing ran; NOT a 500 either, which is the
    QA-O1 defect. The sentence is
    :func:`local_operator.aida.state.op_refusal_sentence` — the same one the
    TUI's ``/aida`` handler renders for the identical refusal, so the terminal
    and the desktop cannot drift into two accounts of it (the two are pinned
    together by ``tests/unit/server/test_desktop_aida.py``).

    Why not a ``retry_after_ms``: no consumer on this path (the client reads it
    into ``DesktopControlError.retryAfterMs`` for the completion ladder), and the
    only number available would be the wait this request has already spent, not a
    cooldown the caller owes. The code is the fact; the sentence says the rest.

    NOT the ``busy`` word's receipt below: that word is ``resume``'s arm attempt
    AFTER the unpause landed (round 3d, N2), so she really is active again —
    while this refusal is the op never running at all.
    """
    from local_operator.aida import state as aida_state

    aida_state.note_lock_refusal(f"the {verb} command", exc)
    return HTTPException(
        409,
        _wd.desktop_refusal(error=aida_state.op_refusal_sentence(verb, name, exc)).envelope(
            code="aida_store_busy"
        ),
    )


@router.get("/v1/desktop/aida", response_model=CRUDResponse[AidaState])
async def get_aida(request: Request) -> CRUDResponse[AidaState]:
    """Her state. Never creates: a caller that wants her to exist POSTs ``open``.

    OFF THE EVENT LOOP. The desktop polls this route, and ``_state`` is all
    synchronous file reads -- policy, ledger, naming, identity, and the
    first-run predicate, which on a not-yet-settled greeting scans every
    session directory. Run inline it held the loop for up to 5.3 s per poll on
    a 2,506-session store (2026-11-11 loop rig), stalling every other request
    -- conversation opens included -- behind it.
    """
    return await asyncio.to_thread(_get_aida_reply, _config_dir(request))


def _get_aida_reply(root: Any) -> CRUDResponse[AidaState]:
    from local_operator import aida

    if not aida.enabled(root):
        # NOT a 409 here: the GET is how a renderer DISCOVERS the switch, so it
        # must answer. \u00a73.4 of the design: new UI x disabled backend renders
        # the row hidden and answers a typed /aida with a receipt.
        policy_state = _state(root)
        return _reply(policy_state, f"{policy_state.name} is disabled on this backend.")
    state = _state(root)
    return _reply(state, f"{state.name} state retrieved.")


@router.post("/v1/desktop/aida", response_model=CRUDResponse[AidaOpState])
async def post_aida(body: AidaOp, request: Request) -> CRUDResponse[AidaOpState]:
    """Run one op. Refuses with 409 ``aida_disabled`` on a disabled install."""
    from local_operator import aida
    from local_operator.aida import naming, onboarding, proactive
    from local_operator.aida import state as aida_state
    from local_operator.wakes.lock import WakeLockBusy, WakeLockUnavailable

    root = _config_dir(request)
    name = naming.display_name(root)
    if not aida.enabled(root):
        raise _refuse_disabled(body.op, name)

    if body.op == "status":
        return _op_reply(_state(root), f"{name} state retrieved.")

    if body.op in ("open", "greet"):
        # BOTH ENSURE, per the contract: greet is a first-run conversation, and
        # a client that greets without opening first must not need a second
        # call. Disabled was refused above; a bootstrap failure answers 500 so
        # the client can retry rather than silently getting a session id that
        # does not exist.
        session_id = await aida.ensure_session(root)
        if session_id is None:
            raise HTTPException(
                500,
                _wd.aida_bootstrap_failed(name=name).envelope(code="aida_bootstrap_failed"),
            )
        if body.op == "greet":
            # ``surface=desktop``: the route is called by the window the person
            # is looking at, which is what makes it one of the two attended
            # entries into the greeting ledger (audit A1).
            outcome = await onboarding.greet(root, session_id, surface=onboarding.SURFACE_DESKTOP)
            state = _state(root)
            if outcome == "no-provider":
                # THE ONE REFUSAL THE CONTRACT NAMES: nothing is stamped, so
                # the greeting fires after setup completes.
                raise HTTPException(
                    409,
                    _wd.aida_no_provider(name=name).envelope(code="aida_no_provider"),
                )
            if outcome == "paused":
                return _op_reply(
                    state,
                    f"{name} is paused, so the greeting is being held; /aida resume "
                    "delivers it.",
                )
            if outcome == "owner":
                return _op_reply(
                    state,
                    f"{name} is open in another window; she will say hello there.",
                    held=True,
                )
            if outcome == "busy":
                raise _refuse_lock(body.op, name, WakeLockBusy("aida store lock busy")) from None
            if outcome == "failed":
                raise HTTPException(
                    500,
                    _wd.aida_greet_failed().envelope(code="aida_greet_failed"),
                )
            if outcome == "already":
                # ``already`` covers delivered and a racing second arm; the
                # ledger says which, so the sentence matches the fact.
                if onboarding.greeting_state(root) == onboarding.GREETING_DELIVERED:
                    return _op_reply(state, f"{name} has already introduced herself.")
                return _op_reply(state, f"{name} is already on her way to introducing herself.")
            if outcome == "skipped":
                # R-5: NOT the same fact as ``already``. This install already has
                # conversations, so she will never introduce herself here —
                # correct behaviour, and saying "she already has" would be false.
                return _op_reply(
                    state,
                    f"{name} does not introduce herself on an install that already "
                    "has conversations.",
                )
            return _op_reply(state, f"{name} is introducing herself in her conversation.")
        return _op_reply(_state(root), f"{name}'s conversation is ready.")

    session_id = aida_state.session_id_of(root) or ""
    if body.op == "pause":
        try:
            outcome = await proactive.pause(root, session_id)
        except (WakeLockBusy, WakeLockUnavailable) as exc:
            # A PEER HELD THE STORE LOCK FOR THE WHOLE WAIT, so nothing was
            # paused: the refusal is the answer (see `_refuse_lock`).
            raise _refuse_lock(body.op, name, exc) from None
        state = _state(root)
        message = f"{name} is paused; she will not check in proactively."
        if outcome.owner_blocked:
            message += " Her open session applies the hold within a moment."
        return _op_reply(state, message, held=bool(outcome.owner_blocked))

    # resume
    try:
        arm = await proactive.resume(root, session_id)
    except (WakeLockBusy, WakeLockUnavailable) as exc:
        # ``resume`` takes the store lock before it unpauses anything, so a
        # refusal here means the op did not run — NOT the ``busy`` word below,
        # which describes a resume whose unpause landed (see `_refuse_lock`).
        raise _refuse_lock(body.op, name, exc) from None
    state = _state(root)
    if arm == "owner":
        # Correct and expected, not a failure: a live session owns its rows and
        # arms the next occurrence on its own watcher tick.
        return _op_reply(
            state,
            f"{name} is active again; her open session will arm the next check-in.",
            held=True,
        )
    if arm == "no-session":
        return _op_reply(state, f"{name} is active again; her next conversation arms the check-in.")
    if arm == "busy":
        # The store lock was held for the whole wait, so NOTHING was armed on this
        # call (round 3d, N2): the cadence word is new, and the generic sentence
        # below would tell the operator a check-in exists when it does not. The
        # sentence stays calm because the refusal is retryable — the next boot or
        # tick arms it — which is what the TUI's fallback copy says too.
        return _op_reply(
            state,
            f"{name} is active again, but her files were busy just now; "
            "the next check-in arms on her next boot.",
        )
    return _op_reply(state, f"{name} is active again; the next check-in is armed.")
