"""One HTTPS call to a worker's forge.

Runs on the owner device only. Nothing here accepts a URL: a caller passes path
SEGMENTS, each encoded on its own, so a project path or a branch name can never add a
path level, a query or a host. The method is fixed by the adapter's own functions.

The credential is read at the call, travels in one request header, and is blanked out of
everything a forge sends back.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlencode

from local_operator.network.credentials.forge.errors import ForgeRefusal

if TYPE_CHECKING:
    import httpx

    from local_operator.network.credentials.forge.workers import ForgeWorker

#: Per-read limit, and the limit on a whole call: a forge that trickles one byte per
#: read would otherwise hold one of a worker's two threads for ever.
READ_TIMEOUT_S = 30.0
CALL_DEADLINE_S = 60.0

#: A JSON reply above this is refused; the adapter pages everything it lists.
MAX_JSON_BYTES = 8 * 1024 * 1024
#: The most of one job log that is read to find its end.
MAX_LOG_BYTES = 64 * 1024 * 1024
#: The most text one reply carries to the node (a mesh frame may hold 8 MiB, and JSON
#: escaping can multiply a log full of control characters by six).
REPLY_TEXT_BYTES = 256 * 1024

_DETAIL_CHARS = 200


class UnconfirmedWrite(ForgeRefusal):
    """A write went out and its answer did not come back: it may or may not exist.

    Kept apart from every other refusal because only this one makes a blind retry
    dangerous (``requests.ReplayStore`` looks for the write before sending again).
    ``outcome`` tells the borrower and the audit row that this is not a "no".
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message, outcome="unknown")


class StatusRefusal(ForgeRefusal):
    """The forge answered with an error status, kept for the callers that branch on it."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__("forge_error", message)
        self.status = status


def _refuse(message: str) -> ForgeRefusal:
    return ForgeRefusal("forge_error", message)


def one_line(text: str, limit: int = _DETAIL_CHARS) -> str:
    """``text`` as one short printable line."""
    flat = " ".join("".join(ch if ch.isprintable() else " " for ch in text).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _detail(body: bytes) -> str:
    """The forge's own reason, when it gave one that is safe to repeat.

    Only the documented ``message``/``error`` members are read; an HTML page or a proxy
    banner says nothing.
    """
    try:
        decoded = json.loads(body)
    except ValueError:
        return ""
    if not isinstance(decoded, dict):
        return ""
    said = decoded.get("message") or decoded.get("error") or ""
    text = said if isinstance(said, str) else json.dumps(said, ensure_ascii=False)
    return one_line(text)


def _without(secret: bytes, chunks: Iterator[bytes]) -> Iterator[bytes]:
    """``chunks`` with ``secret`` blanked out, also where it lies across two of them.

    The length stays the same, so an offset into a log still means what it meant.
    """
    held = b""
    for chunk in chunks:
        data = (held + chunk).replace(secret, b"*" * len(secret))
        cut = max(0, len(data) - len(secret) + 1)
        held = data[cut:]
        yield data[:cut]
    yield held


def _status_refusal(status: int, detail: str) -> StatusRefusal:
    reasons = {
        401: "the forge did not accept this worker's credential",
        403: "the forge does not allow this worker to do that",
        404: "the forge has no such item, or this worker cannot see it",
        409: "the forge reports a conflict",
        429: "the forge is limiting this worker's calls; try again later",
    }
    if 300 <= status < 400:
        reason = "the forge answered with a redirect, which is not followed"
    elif status >= 500:
        reason = f"the forge failed (HTTP {status})"
    else:
        reason = reasons.get(status, f"the forge refused the request (HTTP {status})")
    return StatusRefusal(f"{reason}: {detail}" if detail else reason, status)


class ForgeHttp:
    """HTTPS to one host as one worker.

    ``before_write`` is the switch re-read. It runs before the connection is made, and again
    once it is ready: finding the host, connecting and TLS can take a minute, and the switch
    may go off meanwhile. Only the send follows the second one.
    ``transport`` exists for tests; production always gets httpx's verifying default.
    """

    def __init__(
        self,
        worker: ForgeWorker,
        *,
        prefix: str,
        headers: Callable[[str], Mapping[str, str]],
        read_token: Callable[[], str],
        before_write: Callable[[], object],
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base = f"https://{worker.host}{prefix}"
        self._headers = headers
        self._read_token = read_token
        self._before_write = before_write
        self._transport = transport

    def _url(self, segments: Sequence[str | int], query: Mapping[str, Any]) -> str:
        parts = []
        for segment in segments:
            text = str(segment)
            # Percent-encoding leaves dots alone, and URL libraries resolve these two.
            if text in ("", ".", ".."):
                raise _refuse("that name cannot be used in a forge address")
            parts.append(quote(text, safe=""))
        url = f"{self._base}/{'/'.join(parts)}"
        return f"{url}?{urlencode(query)}" if query else url

    def _exchange(
        self,
        method: str,
        segments: Sequence[str | int],
        *,
        query: Mapping[str, Any] | None = None,
        body: Mapping[str, Any] | None = None,
        consume: Callable[[Iterator[bytes]], Any],
    ) -> tuple[Any, Mapping[str, str]]:
        import httpx

        url = self._url(segments, query or {})
        writing = method != "GET"
        failed = UnconfirmedWrite if writing else ForgeRefusal
        token = self._read_token()
        secret = token.encode()
        # identity: a compressed reply could expand far past the caps below.
        headers = {**self._headers(token), "Accept-Encoding": "identity"}
        deadline = time.monotonic() + CALL_DEADLINE_S

        def ready(event: str, _info: object) -> None:
            # httpcore reports this between the finished TLS handshake and the first byte of
            # the request; what is raised here stops the request.
            if event.endswith(".send_request_headers.started"):
                self._before_write()

        def chunks(response: httpx.Response) -> Iterator[bytes]:
            if response.headers.get("content-encoding", "identity") != "identity":
                raise failed("forge_error", "the forge sent an encoding that was not asked for")
            for chunk in response.iter_raw():
                if time.monotonic() > deadline:
                    raise failed("forge_error", "the forge took too long to answer")
                yield chunk

        try:
            with httpx.Client(
                timeout=READ_TIMEOUT_S, follow_redirects=False, transport=self._transport
            ) as client:
                request = client.build_request(method, url, headers=headers, json=body)
                if writing:
                    self._before_write()
                    request.extensions["trace"] = ready
                response = client.send(request, stream=True)
                try:
                    status = response.status_code
                    if 200 <= status < 300:
                        return consume(_without(secret, chunks(response))), response.headers
                    said = _first(_without(secret, chunks(response)), 64 * 1024)
                    refusal = _status_refusal(status, _detail(said))
                    if writing and (status >= 500 or status == 408):
                        # A gateway timeout can follow a write the forge did make.
                        raise UnconfirmedWrite(refusal.code, refusal.message)
                    raise refusal
                finally:
                    response.close()
        # ``from None``: an httpx error carries the request, and so its headers.
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise _refuse("the forge could not be reached") from None
        except (httpx.HTTPError, httpx.InvalidURL):
            raise failed("forge_error", "the forge did not finish answering") from None

    def _json(self, method: str, segments: Sequence[str | int], **options: Any) -> tuple[Any, Any]:
        failed = UnconfirmedWrite if method != "GET" else ForgeRefusal

        def decode(chunks: Iterator[bytes]) -> Any:
            data = _first(chunks, MAX_JSON_BYTES + 1)
            if len(data) > MAX_JSON_BYTES:
                raise failed("too_large", "the forge's answer is too large to read")
            try:
                return json.loads(data)
            except ValueError:
                raise failed("forge_error", "the forge's answer could not be read") from None

        return self._exchange(method, segments, consume=decode, **options)

    def get(self, *segments: str | int, **query: Any) -> Any:
        return self._json("GET", segments, query=query)[0]

    def page(
        self, *segments: str | int, page: int, per_page: int, **query: Any
    ) -> tuple[list[Any], int | None]:
        """One page of a list and the number of the next page, if there is one."""
        rows, headers = self._json(
            "GET", segments, query={**query, "page": page, "per_page": per_page}
        )
        if not isinstance(rows, list):
            raise _refuse("the forge's answer could not be read")
        following = str(headers.get("x-next-page") or "").strip()
        # Without the header a full page has to be read as "there may be more".
        if "x-next-page" not in headers and len(rows) >= per_page:
            following = str(page + 1)
        if not following:
            return rows, None
        if not re.fullmatch(r"[0-9]{1,9}", following) or int(following) <= page:
            # Taking this for the last page would pass off part of a list as all of it.
            raise _refuse("the forge's answer could not be read")
        return rows, int(following)

    def write(self, method: str, *segments: str | int, body: Mapping[str, Any]) -> dict[str, Any]:
        """POST or PUT one fixed body; the switch is read again just before it leaves."""
        answer = self._json(method, segments, body=body)[0]
        if not isinstance(answer, dict):
            raise UnconfirmedWrite("forge_error", "the forge's answer could not be read")
        return answer

    def text_window(self, *segments: str | int, offset: int | None) -> dict[str, Any]:
        """Up to ``REPLY_TEXT_BYTES`` of a text file: from ``offset``, or its end.

        Read as a stream and kept as a window, so a huge log costs time but not memory.
        """

        def window(chunks: Iterator[bytes]) -> dict[str, Any]:
            kept = bytearray()
            seen = 0
            whole = True
            for chunk in chunks:
                if offset is None:
                    kept += chunk
                    if len(kept) > 2 * REPLY_TEXT_BYTES:
                        del kept[:-REPLY_TEXT_BYTES]
                elif len(kept) < REPLY_TEXT_BYTES and seen + len(chunk) > offset:
                    kept += chunk[max(0, offset - seen) :]
                seen += len(chunk)
                if seen >= MAX_LOG_BYTES:
                    whole = False
                    break
            if offset is None:
                del kept[: max(0, len(kept) - REPLY_TEXT_BYTES)]
                start = seen - len(kept)
            else:
                del kept[REPLY_TEXT_BYTES:]
                start = min(offset, seen)
            end = start + len(kept)
            return {
                "text": kept.decode("utf-8", "replace"),
                "offset": start,
                "end": end,
                "size": seen,
                # False: the log goes on past the most that is read here.
                "size_is_total": whole,
                "cut": start > 0 or end < seen or not whole,
            }

        return self._exchange("GET", segments, consume=window)[0]


def _first(chunks: Iterator[bytes], limit: int) -> bytes:
    data = bytearray()
    for chunk in chunks:
        data += chunk
        if len(data) >= limit:
            break
    return bytes(data[:limit])
