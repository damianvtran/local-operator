"""Opt-in, public-only picture acquisition for Markdown citations.

Page bytes never leave the fetch, and a picture never enters its text result.
A direct URL is a one-download operation unless the caller also needs page
text. In particular, a slow or scripted product page cannot hide a known CDN
photo. A failed image still leaves the ordinary source text useful.
"""

from __future__ import annotations

import asyncio
import io
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote, urlsplit

from local_operator.harness.types import AttachmentContent
from local_operator.imaging import IMAGE_MAX_PIXELS
from local_operator.session.attachments import cache_media
from local_operator.team_bridge.link_preview.extract import (
    MAX_URL_CHARS,
    decode_markup,
    extract_metadata,
    is_html_type,
    sniff_raster,
)
from local_operator.team_bridge.link_preview.service import (
    IMAGE_MAX_BYTES,
    MEDIA_DEADLINE_S,
    preview_fetcher,
)
from local_operator.web_fetch.models import FetchBytes, FetchResult, WebFetchSettings
from local_operator.web_fetch.service import (
    FetchError,
    WebFetchService,
    validate_public_url,
)

# Only the publisher's representative photo, never a walk of arbitrary <img>
# tags, favicons or known site-wide art. Explicit URLs disambiguate variants.
_SITE_ART = re.compile(
    r"(?:^|[^a-z0-9])(?:favicon|icon|logo|placeholder|default|banner|hero|sprite|no[-_]?image)"
    r"(?:[^a-z0-9]|$)",
    re.I,
)


def _representative(page: FetchBytes) -> str | None:
    content_type = page.headers.get("content-type", "")
    if not is_html_type(content_type):
        return None
    metadata = extract_metadata(decode_markup(page.body, content_type), base_url=page.final_url)
    url = metadata.image_url
    if not url or url == metadata.icon_url or _SITE_ART.search(unquote(urlsplit(url).path)):
        return None
    return url


def _retain(body: bytes) -> AttachmentContent | None:
    from PIL import Image

    raster = sniff_raster(body)
    if not raster or raster.mime not in {"image/png", "image/jpeg", "image/webp"}:
        return None
    # Magic and header dimensions are hints, not proof. Restrict the decoders,
    # bound the actual canvas before load, and reject animated containers, which
    # could otherwise serve many frames while paying only for the first.
    with Image.open(io.BytesIO(body), formats=("JPEG", "PNG", "WEBP")) as image:
        width, height = image.size
        if (
            width * height > IMAGE_MAX_PIXELS
            or min(width, height) < 160  # don't upscale icons into the 160px phone thumbnail
            or getattr(image, "is_animated", False)
        ):
            return None
        image.load()
    return cache_media(body, raster.mime, width=width, height=height)


@dataclass
class PhotoRequest:
    target: str
    image: AttachmentContent | None = None

    async def fetch(
        self,
        url: str,
        settings: WebFetchSettings,
        *,
        raw: bool,
        query: str | None,
        max_bytes: int | None,
        timeout_seconds: float | None,
        transport: Any,
    ) -> FetchResult | None:
        service = preview_fetcher(settings, transport=transport)
        loop = asyncio.get_running_loop()
        timeout = timeout_seconds or settings.timeout_seconds
        deadline = loop.time() + timeout
        ceiling = min(IMAGE_MAX_BYTES, settings.max_bytes, max_bytes or settings.max_bytes)
        direct = self.target != "auto"
        if direct:
            # Even when not reading the page, never pair media with a refused
            # source (credentials, private network, or malformed destination).
            async with asyncio.timeout(timeout):
                await asyncio.to_thread(validate_public_url, url, allow_private=False)
            if not (raw or query):
                self.image = await self._download(service, self.target, ceiling, deadline)
                if self.image:
                    return None

        source: list[FetchBytes] = []
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise FetchError("web_fetch timed out")
        # Capture also disables alternate-document probes: even a direct photo
        # must be paired with the exact page requested, not a .md sibling.
        read_page = service.fetch(
            url, raw=raw, max_bytes=max_bytes, timeout_seconds=remaining, capture=source.append
        )
        if direct and (raw or query):
            # Explicit page reads get the full remaining budget, even when it
            # is shorter than the media slice. Join both on error too: a failed
            # page can still have a valid photo. Cancelling gather stops both.
            page, image = await asyncio.gather(
                read_page,
                self._download(service, self.target, ceiling, deadline),
                return_exceptions=True,
            )
            if isinstance(image, BaseException):
                raise image
            self.image = image
            if isinstance(page, BaseException):
                raise page
            return page

        page = await read_page
        if not direct and 200 <= page.status < 300 and source:
            self.image = await self._download(service, source[0], ceiling, deadline)
        return page

    @staticmethod
    async def _download(
        service: WebFetchService, target: str | FetchBytes, ceiling: int, deadline: float
    ) -> AttachmentContent | None:
        # Per-read HTTP timeouts restart on each chunk. Cap discovery, redirects,
        # the entire stream and decode together, not just one socket operation.
        remaining = min(deadline - asyncio.get_running_loop().time(), MEDIA_DEADLINE_S)
        if remaining <= 0:
            return None
        try:
            async with asyncio.timeout(remaining):
                url = (
                    target
                    if isinstance(target, str)
                    else await asyncio.to_thread(_representative, target)
                )
                if not url or len(url) > MAX_URL_CHARS or not url.lower().startswith("https://"):
                    return None
                fetched = await service.fetch_bytes(
                    url,
                    max_bytes=ceiling,
                    timeout_seconds=remaining,
                    https_only=True,
                )
                if fetched.status != 200 or not fetched.complete or len(fetched.body) > ceiling:
                    return None
                return await asyncio.to_thread(_retain, fetched.body)
        except Exception:
            # Optional: decode errors, policy refusals and even a full store
            # must never replace the page. Cancellation still propagates.
            return None
