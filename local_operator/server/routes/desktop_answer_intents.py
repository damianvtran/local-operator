"""Routes for durable answer intents: the applier owner and the bounded status read.

``POST /v1/desktop/sessions/{id}/answers`` (and ``/answers/batch``) live where they
always lived — ``routes/desktop_sessions.py`` — because their body models, refusal
ladder and every existing caller are there. This module owns the PROCESS-SINGLETON
that drains what those routes accept: the
:class:`~local_operator.server.utils.answer_intents.AnswerApplier` on
``app.state.answer_applier``, built lazily (like ``desktop_settings_intents``),
and ``GET /v1/desktop/answer-intents`` — every intent's durable outcome, the
baseline a client reads on boot and on each feed reconnect because the
``answer_intent`` feed frame is live-only.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Query, Request

from local_operator.server.desktop import require_desktop
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.utils.answer_intents import AnswerApplier, BridgeAnswerDriver
from local_operator.server.utils.executors import get_executors

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Desktop answer intents"], dependencies=[Depends(require_desktop)])


def ensure_answer_applier(app: Any) -> AnswerApplier:
    """The process's ONE answer applier, created lazily.

    The driver holds the ``app`` (through a request shim), never a captured pool:
    the apply path calls the desktop routes' own lazy ``host()`` per attempt, so
    the applier neither builds a session pool at boot with nothing to do nor keeps
    a stale one. Frames are published only when a feed already exists: with no
    feed there is no subscriber, and every client reads ``GET`` on connect.
    """
    applier = getattr(app.state, "answer_applier", None)
    if applier is not None:
        return applier
    from local_operator.server.desktop_idle_update import stopping

    def publish(session_id: str, intent: dict[str, Any]) -> None:
        feed = getattr(app.state, "desktop_feed", None)
        if feed is not None:
            feed.publish_answer_intent(session_id, intent)

    applier = AnswerApplier(
        app.state.config_manager.config_dir,
        BridgeAnswerDriver(app),
        executors=get_executors(app),
        publish=publish,
        update_stopping=lambda: stopping(app),
    )
    app.state.answer_applier = applier
    return applier


async def resume_answer_intents(app: Any) -> int:
    """Boot hook: re-arm every queue left active, and never leak a task failure.

    A bare ``create_task(resume())`` leaves an unretrieved task exception when the
    resume raises (and then an "exception was never retrieved" at shutdown); this
    logs it the way the lazily created applier's other failures are logged and
    reports 0 sessions instead.
    """
    try:
        return await ensure_answer_applier(app).resume()
    except Exception:  # noqa: BLE001 - a resume failure must never fail startup
        logger.warning("answer intents could not be resumed", exc_info=True)
        return 0


@router.get("/v1/desktop/answer-intents", response_model=CRUDResponse[dict[str, Any]])
async def list_answer_intents(request: Request, session_id: str | None = Query(default=None)):
    """Every session's retained answer outcomes (newest first), body-less.

    The bounded status a UI reads when a POST answered its ACCEPTANCE (202)
    instead of the owner's receipt: ``state`` moves ``pending`` → ``applied`` or
    ``failed`` with the refusal's own ``error {code, text, status}``.
    """
    applier = ensure_answer_applier(request.app)
    intents = await applier.snapshot(session_id)
    return CRUDResponse(status=200, message="Desktop session result.", result={"intents": intents})
