"""The settled answer outcome, for the answer/refusal route tests.

PR #6089 (durable answer intents) gave ``POST .../answers`` (and
``/answers/batch``) a durable contract: the route fsyncs an ordered intent and
waits at most ``ANSWER_GRACE_S`` (75 ms) for the background applier to settle
it. A responsive owner still gets the exact synchronous reply -- the 200
receipt or the refusal's own ``HTTPException`` -- but when the apply outlasts
the grace (a first-use read on a loaded CI runner is enough) the POST answers
202 ``AnswerReceipt(state="pending", intent_id=..., seq=...)`` and the SAME
outcome lands on the durable intent:

* ``state == "applied"`` with the route's ``result`` payload, or
* ``state == "failed"`` with ``detail == {"http_status": <n>, "detail": <route
  detail>}`` (the exact refusal the synchronous path replays).

A test that reads only the first response therefore races the 75 ms grace.
:func:`settled_answer` waits out a 202 acceptance and returns the synchronous
response shape either way, so the assertion is about the outcome (status,
detail, receipt) and never about which side of the grace the applier landed.
"""

from __future__ import annotations

import json
from typing import Any


class _SettledResponse:
    """The synchronous response shape, reconstructed from a settled intent."""

    def __init__(self, status_code: int, body: Any) -> None:
        self.status_code = status_code
        self._body = body
        self.text = json.dumps(body)

    def json(self) -> Any:
        return self._body


async def settled_answer(app: Any, session_id: str, response: Any, *, timeout: float = 5.0) -> Any:
    """``response`` for an answers POST, with a 202 acceptance settled first.

    A non-202 response is returned unchanged (the synchronous path already
    settled inside the grace); a 202 is waited out on the app's own applier and
    replayed through the route's ``_settled_answer_response`` so the caller
    sees the exact status and body the synchronous path would have sent.
    """
    if response.status_code != 202:
        return response
    from fastapi import HTTPException
    from fastapi.encoders import jsonable_encoder

    from local_operator.server.routes.desktop_answer_intents import (
        ensure_answer_applier,
    )
    from local_operator.server.routes.desktop_sessions import _settled_answer_response

    applier = ensure_answer_applier(app)
    intent_id = str(response.json()["result"]["intent_id"])
    settled = await applier.wait_settled(session_id, intent_id, timeout)
    assert settled is not None, f"answer intent {intent_id} did not settle in {timeout}s"
    try:
        reply = _settled_answer_response(settled)
    except HTTPException as exc:
        return _SettledResponse(int(exc.status_code), {"detail": exc.detail})
    return _SettledResponse(200, jsonable_encoder(reply))
