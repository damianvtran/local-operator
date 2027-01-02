"""Bounded, metadata-only timing receipts posted by the relay web client.

The relay web app is a renderer of conversations beside the desktop window and
the native app, but it had no receipt door: the desktop renderer posts
``POST /v1/desktop/interactions/receipt`` and an offline reader can measure
click -> painted per surface, while relay-web opens could only be inferred from
the daemon's request log (server work, not paint).

``POST /api/interactions/receipt`` is relay-web's door. The body follows the
same shape discipline as the desktop ``OpenReceipt``: bounded epoch-ms numbers
and ids only, ``extra="forbid"``, no free-text field of any kind, so
conversation content cannot reach the interaction log through this route. The
closed ``surface`` label is fixed by the ROUTE to ``relay-web`` and never
accepted from the client -- a body carrying ``surface`` is refused as an
unknown key, so a relay-web receipt cannot claim to be another surface.

Rows are recorded through ``local_operator.server.interaction_timing.record_receipt``
-- the SAME off-loop bounded writer the desktop route uses -- so both surfaces
land in one ``desktop-interactions.log`` as ``op:"receipt"`` rows and the
existing reader (``python -m scripts.bench_interactions --receipts``) groups
them by ``surface`` without a second parser. The write is queued off the event
loop in a bounded queue: a slow disk or a full queue drops a receipt, never the
request.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictFloat

#: The ONE bound authority: the route model and the logger in
#: ``interaction_timing`` share these, so a value the route accepts is never
#: silently dropped on write. Imported lazily here (this module is only
#: imported by the receipt route) so the daemon's import path stays light.
from local_operator.server.interaction_timing import (
    MAX_RECEIPT_EPOCH_MS,
    MAX_RECEIPT_SPAN_MS,
)

#: The closed surface label this route stamps on every row. Never client-supplied.
CLOSED_SURFACE = "relay-web"
#: The route refuses any body larger than this before parsing: a receipt is nine
#: short JSON fields (well under 1 KiB); the cap only stops an authenticated
#: caller making the relay buffer and parse megabytes it would refuse anyway.
RECEIPT_BODY_MAX_BYTES = 4096
STREAM_ID_PATTERN = r"^[0-9a-f]{32}$"
SESSION_ID_PATTERN = r"^(?:[0-9a-f]{12}|[0-9a-f]{32})$"

ReceiptEpochMs = Annotated[StrictFloat, Field(ge=0, le=MAX_RECEIPT_EPOCH_MS)]
ReceiptSpanMs = Annotated[StrictFloat, Field(ge=0, le=MAX_RECEIPT_SPAN_MS)]


class RelayOpenReceipt(BaseModel):
    """The relay web client's bounded timing receipt for ONE conversation open.

    Stamps are the client's own epoch milliseconds: click (user gesture) ->
    routed (store opened the session's stream) -> parsed (seed projection
    applied) -> painted (after the frame painted). Every field is a number or
    an id: there is deliberately no free-text field, so conversation content
    cannot reach the interaction log through this route, and ``extra="forbid"``
    (with ``allow_inf_nan=False``) refuses unknown keys and non-finite numbers
    before the handler runs. The ``surface`` label is NOT a field here: the
    route fixes it to :data:`CLOSED_SURFACE`.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    #: 16 random bytes from the web client as lowercase hex: the join key for
    #: this one open (the client generates it once per stream creation).
    stream_id: Annotated[str, Field(pattern=STREAM_ID_PATTERN)]
    session_id: Annotated[str, Field(pattern=SESSION_ID_PATTERN)]
    click_ms: ReceiptEpochMs
    routed_ms: ReceiptEpochMs
    parsed_ms: ReceiptEpochMs
    painted_ms: ReceiptEpochMs

    def row_fields(self) -> dict[str, object]:
        """The validated stamps with the route-fixed ``surface`` label."""
        return {**self.model_dump(), "surface": CLOSED_SURFACE}


__all__ = [
    "CLOSED_SURFACE",
    "MAX_RECEIPT_EPOCH_MS",
    "MAX_RECEIPT_SPAN_MS",
    "RECEIPT_BODY_MAX_BYTES",
    "ReceiptEpochMs",
    "ReceiptSpanMs",
    "RelayOpenReceipt",
]
