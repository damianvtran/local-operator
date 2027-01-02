"""Bounded, metadata-only timing receipts posted by the relay's clients.

The relay web app is a renderer of conversations beside the desktop window and
the native app, but it had no receipt door: the desktop renderer posts
``POST /v1/desktop/interactions/receipt`` and an offline reader can measure
click -> painted per surface, while relay-web opens could only be inferred from
the daemon's request log (server work, not paint).

``POST /api/interactions/receipt`` is the relay's door for BOTH clients the
relay serves: the browser (stamped ``surface: "relay-web"``) and the native app
(stamped ``surface: "native"``). The body follows the same shape discipline as
the desktop ``OpenReceipt``: bounded epoch-ms numbers and ids only,
``extra="forbid"``, no free-text field of any kind, so conversation content
cannot reach the interaction log through this route. The closed ``surface``
label is never accepted from the client -- a body carrying ``surface`` is refused
as an unknown key -- and is derived by the route from the authenticated
request: the browser's signed cookie alone means ``relay-web``, while ``native``
is earned only by the relay's existing device-custody credential
(``X-Lop-Device`` + ``X-Lop-Device-Key``, verified against the live device
registry; see ``push_devices.verify_device_key``). ``ROUTE_SURFACES`` is the
closed allowlist of labels the route may stamp, and ``row_fields`` refuses any
other value, so no surface outside it can reach the log.

Rows are recorded through ``local_operator.server.interaction_timing.record_receipt``
-- the SAME off-loop bounded writer the desktop route uses -- so all surfaces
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

#: The closed surface label the browser (cookie-only) path stamps. Never
#: client-supplied.
CLOSED_SURFACE = "relay-web"
#: The closed surface label a request that proves custody of a live device
#: credential stamps -- the native app's existing scope. Never client-supplied.
NATIVE_SURFACE = "native"
#: The closed allowlist of surfaces this route can stamp. The route derives the
#: label from the authenticated request and ``row_fields`` refuses anything
#: outside this tuple, so an unlisted label can never reach the interaction log.
ROUTE_SURFACES: tuple[str, ...] = (CLOSED_SURFACE, NATIVE_SURFACE)
#: The route refuses any body larger than this before parsing: a receipt is nine
#: short JSON fields (well under 1 KiB); the cap only stops an authenticated
#: caller making the relay buffer and parse megabytes it would refuse anyway.
RECEIPT_BODY_MAX_BYTES = 4096
STREAM_ID_PATTERN = r"^[0-9a-f]{32}$"
SESSION_ID_PATTERN = r"^(?:[0-9a-f]{12}|[0-9a-f]{32})$"

ReceiptEpochMs = Annotated[StrictFloat, Field(ge=0, le=MAX_RECEIPT_EPOCH_MS)]
ReceiptSpanMs = Annotated[StrictFloat, Field(ge=0, le=MAX_RECEIPT_SPAN_MS)]


class RelayOpenReceipt(BaseModel):
    """A relay client's bounded timing receipt for ONE conversation open.

    Shared by the browser and the native app: the body shape is identical.
    Stamps are the client's own epoch milliseconds: click (user gesture) ->
    routed (route/stream opened) -> parsed (seed snapshot applied) -> painted
    (after the frame painted). Every field is a number or an id: there is
    deliberately no free-text field, so conversation content cannot reach the
    interaction log through this route, and ``extra="forbid"`` (with
    ``allow_inf_nan=False``) refuses unknown keys and non-finite numbers before
    the handler runs. The ``surface`` label is NOT a field here: the route
    derives it from the authenticated request (:data:`ROUTE_SURFACES`).
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    #: 16 random bytes from the client as lowercase hex: the join key for
    #: this one open (the client generates it once per stream creation).
    stream_id: Annotated[str, Field(pattern=STREAM_ID_PATTERN)]
    session_id: Annotated[str, Field(pattern=SESSION_ID_PATTERN)]
    click_ms: ReceiptEpochMs
    routed_ms: ReceiptEpochMs
    parsed_ms: ReceiptEpochMs
    painted_ms: ReceiptEpochMs

    def row_fields(self, surface: str = CLOSED_SURFACE) -> dict[str, object]:
        """The validated stamps with the route-derived ``surface`` label.

        ``surface`` is chosen by the route from the authenticated request (never
        the body) and must be on the closed allowlist :data:`ROUTE_SURFACES`; an
        unlisted value is a programmer error, not a row.
        """
        if surface not in ROUTE_SURFACES:
            raise ValueError(f"surface {surface!r} is not in ROUTE_SURFACES")
        return {**self.model_dump(), "surface": surface}


def receipt_capability() -> dict[str, object]:
    """``capabilities.interaction_receipt`` for the relay session listing.

    ``version: 2`` added the ``native`` surface; ``surfaces`` publishes the
    closed allowlist the route accepts so a client gates on the surface it
    intends to be stamped as (``surfaces`` contains ``"native"``) rather than
    on a relay build number. An older relay omits the key entirely.
    """
    return {"available": True, "version": 2, "surfaces": list(ROUTE_SURFACES)}


__all__ = [
    "CLOSED_SURFACE",
    "MAX_RECEIPT_EPOCH_MS",
    "MAX_RECEIPT_SPAN_MS",
    "NATIVE_SURFACE",
    "RECEIPT_BODY_MAX_BYTES",
    "ROUTE_SURFACES",
    "ReceiptEpochMs",
    "ReceiptSpanMs",
    "RelayOpenReceipt",
    "receipt_capability",
]
