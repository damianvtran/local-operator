"""One HTTPS call to a worker's forge.

Runs on the owner device only. Nothing here accepts a URL: a caller passes path
SEGMENTS, each encoded on its own, so a project path or a branch name can never add a
path level, a query or a host. The method is fixed by the adapter's own functions.

The credential is read at the call, travels in one request header, and is blanked out of
everything a forge sends back.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import socket
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlencode, urlsplit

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
        base: str,
        headers: Callable[[str], Mapping[str, str]],
        read_token: Callable[[], str],
        before_write: Callable[[], object],
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        assert base.startswith("https://")
        self.worker = worker
        self._base = base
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
        location: bool = False,
    ) -> tuple[Any, Mapping[str, str]]:
        """One request. ``location`` asks for the target of a redirect INSTEAD of a body;
        every other caller gets a redirect as a refusal."""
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
                    if location and status in (302, 307):
                        return response.headers.get("location", ""), response.headers
                    if 200 <= status < 300 and not location:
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
        self, *segments: str | int, page: int, per_page: int, rows_in: str = "", **query: Any
    ) -> tuple[list[Any], int | None]:
        """One page of a list and the number of the next page, if there is one.

        ``rows_in`` names the member holding the list when the answer is an object.
        """
        rows, headers = self._json(
            "GET", segments, query={**query, "page": page, "per_page": per_page}
        )
        if rows_in:
            rows = rows.get(rows_in) if isinstance(rows, dict) else None
        if not isinstance(rows, list):
            raise _refuse("the forge's answer could not be read")
        following = str(headers.get("x-next-page") or "").strip()
        # GitHub names the next page in ``Link`` and may send short pages. Without either
        # header a full page has to be read as "there may be more".
        more = re.search(r"\brel\s*=\s*\"?[^\",;]*\bnext\b", str(headers.get("link") or ""))
        if "x-next-page" not in headers and (more or len(rows) >= per_page):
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

    def delete(self, *segments: str | int) -> None:
        """Used for one thing: ending a token the owner made itself."""
        self._exchange("DELETE", segments, consume=lambda _chunks: None)

    def text_window(self, *segments: str | int, offset: int | None) -> dict[str, Any]:
        """Up to ``REPLY_TEXT_BYTES`` of a text file: from ``offset``, or its end.

        Read as a stream and kept as a window, so a huge log costs time but not memory.
        """
        return self._exchange("GET", segments, consume=_window(offset))[0]

    def handed_out_text(self, *segments: str | int, offset: int | None) -> dict[str, Any]:
        """:meth:`text_window` for a file the forge keeps on another host.

        GitHub answers a request for a job's log with a signed address elsewhere. That one
        address, from the forge's own verified answer, is followed ONCE. It works for anybody
        who has it, so it is kept out of every message and log.
        """
        with _unlogged():
            target = self._exchange("GET", segments, consume=_nothing, location=True)[0]
            secret = self._read_token().encode()

            def window(chunks: Iterator[bytes]) -> dict[str, Any]:
                return _window(offset)(_without(secret, chunks))

            return _fetch_handed_out(target, window, self._transport)


def _nothing(_chunks: Iterator[bytes]) -> str:
    return ""


def _window(offset: int | None) -> Callable[[Iterator[bytes]], dict[str, Any]]:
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

    return window


# -- a file the forge hands out from another host ---------------------------------------------

_quiet = threading.local()


class _DropWhileQuiet(logging.Filter):
    """httpx logs each request's address, and httpcore each answer's headers."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not getattr(_quiet, "on", False)


# Installed once and switched per thread: adding and removing filters around each call would
# race with other threads that log at the same moment.
_FILTER = _DropWhileQuiet()
for _name in ("httpx", "httpcore.connection", "httpcore.http11", "httpcore.http2"):
    logging.getLogger(_name).addFilter(_FILTER)


@contextmanager
def _unlogged() -> Iterator[None]:
    _quiet.on = True
    try:
        yield
    finally:
        _quiet.on = False


def _resolve(host: str) -> list[str]:
    found = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(str(row[4][0]) for row in found))


_NAT64 = ipaddress.ip_network("64:ff9b::/96")


def _is_public(address: str) -> bool:
    """Whether ``address`` is on the public internet, whatever it is wrapped in."""
    try:
        ip = ipaddress.ip_address(address.partition("%")[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        inner = ip.ipv4_mapped or ip.sixtofour
        if ip in _NAT64:
            inner = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if inner is not None:
            return _is_public(str(inner))
        if ip.teredo is not None:
            return False
    return ip.is_global and not ip.is_multicast


def _fetch_handed_out(
    target: str, consume: Callable[[Iterator[bytes]], Any], transport: httpx.BaseTransport | None
) -> Any:
    """GET ``target`` without any credential, from an address that was checked first.

    The connection goes to the checked ADDRESS, with the name kept for the certificate, so a
    second lookup cannot point it at the owner's own network in between.
    """
    import httpx

    refused = "the forge handed the file out from an address that is not allowed"
    try:
        parts = urlsplit(target)
        host, port = parts.hostname or "", parts.port
    except ValueError:
        raise _refuse(refused) from None
    if parts.scheme != "https" or not host or port not in (None, 443) or "@" in parts.netloc:
        raise _refuse(refused)
    try:
        addresses = _resolve(host)
    except (OSError, UnicodeError):
        raise _refuse("the host of the forge's file was not found") from None
    if not addresses or not all(_is_public(address) for address in addresses):
        raise _refuse(refused)
    deadline = time.monotonic() + CALL_DEADLINE_S
    path = parts.path + (f"?{parts.query}" if parts.query else "")

    def chunks(response: httpx.Response) -> Iterator[bytes]:
        if response.headers.get("content-encoding", "identity") != "identity":
            raise _refuse("the forge sent an encoding that was not asked for")
        for chunk in response.iter_raw():
            if time.monotonic() > deadline:
                raise _refuse("the forge took too long to answer")
            yield chunk

    # No proxy from the environment: it would look the name up again by itself.
    with httpx.Client(
        timeout=READ_TIMEOUT_S, follow_redirects=False, trust_env=False, transport=transport
    ) as client:
        for address in addresses[:3]:
            shown = f"[{address}]" if ":" in address else address
            try:
                with client.stream(
                    "GET",
                    f"https://{shown}{path}",
                    headers={"Host": host, "Accept-Encoding": "identity"},
                    extensions={"sni_hostname": host},
                ) as response:
                    if response.status_code != 200:
                        raise StatusRefusal(
                            f"the forge's file could not be read (HTTP {response.status_code})",
                            response.status_code,
                        )
                    return consume(chunks(response))
            except (httpx.ConnectError, httpx.ConnectTimeout):
                continue
            except (httpx.HTTPError, httpx.InvalidURL):
                raise _refuse("the forge did not finish answering") from None
    raise _refuse("the host of the forge's file could not be reached")


def _first(chunks: Iterator[bytes], limit: int) -> bytes:
    data = bytearray()
    for chunk in chunks:
        data += chunk
        if len(data) >= limit:
            break
    return bytes(data[:limit])
