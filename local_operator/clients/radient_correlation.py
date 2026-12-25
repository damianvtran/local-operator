"""Shared telemetry without the synchronous client's cold imports on the decision path.

Harness/version/User-Agent attribution headers live in the sibling stdlib-only
:mod:`local_operator.clients.radient_attribution` module and are merged by each
Radient call site's own gate rather than by ``_correlation_headers``.
"""

import re
import uuid
from typing import Dict, Optional

#: The Radient CLIENT CORRELATION headers (docs.radienthq.com, "Client
#: correlation headers"): optional telemetry that makes our records and the
#: server's usage row point at each other — ``client_session_id`` lands on the
#: usage record and is readable back through the tenant-scoped usage surface.
#: The values are opaque to the server (never money, never routing), and the
#: grammar is ``[A-Za-z0-9._:-]{1,64}``.
CORRELATION_HEADER_SESSION_ID = "X-Radient-Client-Session-Id"
CORRELATION_HEADER_REQUEST_ID = "X-Radient-Client-Request-Id"

#: The server IGNORES an ungrammatical value rather than refusing the request
#: ("an optional telemetry header must not fail a paid request"), so we drop one
#: client-side: sending bytes the other end is documented to discard is noise,
#: and a local session id is arbitrary text (a path-ish string can be longer
#: than 64 characters or carry a slash).
_CORRELATION_VALUE_RE = re.compile(r"[A-Za-z0-9._:-]{1,64}\Z")


def _correlation_headers(
    session_id: Optional[str], client_request_id: Optional[str]
) -> Dict[str, str]:
    """The correlation headers for one call, omitting ungrammatical values.

    Both are optional and independent: a call that knows its session but has no
    request id sends only the session header, and a caller that knows neither
    sends none — the request is then byte-identical to the pre-correlation one,
    which is what makes this safe against older servers (they ignore the
    headers, and absence is the legacy shape).
    """
    headers: Dict[str, str] = {}
    for name, value in (
        (CORRELATION_HEADER_SESSION_ID, session_id),
        (CORRELATION_HEADER_REQUEST_ID, client_request_id),
    ):
        text = str(value or "").strip()
        if text and _CORRELATION_VALUE_RE.match(text):
            headers[name] = text
    return headers


def new_correlation_id() -> str:
    """A fresh value for ``X-Radient-Client-Request-Id`` (PR-3).

    Minted once per logical client call and passed to every attempt of it: the
    hub writes one usage row per admitted request, so a retry that minted a
    new id would leave the earlier row unjoinable from our side, which is the
    only side that knows the two attempts were one call.

    Hex rather than dashed UUID text: the header grammar is
    ``[A-Za-z0-9._:-]{1,64}``, and the domain-free 32-character form keeps
    every value inside it by construction.
    """
    return uuid.uuid4().hex
