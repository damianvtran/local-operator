"""Custody-aware bearer auth for the owner device's MCP connections (S3).

While Radient Cloud holds a ``refresh_custody`` lease for an MCP server's OAuth
grant, the lease service is the single refresher (design §4.6.2). This module is
the ``httpx2.Auth`` injected at the MCP client seam instead of the SDK
``OAuthClientProvider``: it resolves the access token from the lease service's
``POST /credential-leases/:id/bearer`` route through
:func:`~local_operator.remote_compute.credential_lease_custody.resolve_custody_bearer`
and sets it on each request.

The token lives in process memory only — the per-lease cache owned by the
custody module (with the same 5-minute expiry leeway the server uses). Nothing
here writes ``auth.db``, the secret store, a log line or a transcript.

``httpx2`` deliberately, not ``httpx``: the MCP SDK's transports are built on a
separate ``httpx2`` distribution and type their ``auth`` parameter as
``httpx2.Auth`` (see ``network/credentials/mcp_bearer.py``).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import httpx2

logger = logging.getLogger(__name__)

HTTP_UNAUTHORIZED = 401


class CustodyBearerAuth(httpx2.Auth):
    """Set the bearer the lease service resolves; re-resolve once on a 401."""

    def __init__(
        self,
        *,
        key: str,
        url: str = "",
        config_dir: Path | None = None,
        client: Any = None,
    ) -> None:
        self.key = key
        self.url = url
        self._config_dir = config_dir
        self._client = client

    async def _resolve(self, *, force: bool = False) -> str:
        from local_operator.remote_compute.credential_lease_custody import (
            resolve_custody_bearer,
        )

        try:
            bearer = await resolve_custody_bearer(
                self.key,
                config_dir=self._config_dir,
                client=self._client,
                force=force,
            )
        except Exception as exc:  # noqa: BLE001 — never fail a connect with a traceback
            logger.warning(
                "custody bearer resolution failed for %s: %s", self.key, type(exc).__name__
            )
            return ""
        return bearer.access_token

    async def async_auth_flow(
        self, request: httpx2.Request
    ) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        bearer = await self._resolve()
        if not bearer:
            yield request
            return
        request.headers["Authorization"] = f"Bearer {bearer}"
        response = yield request
        if response.status_code != HTTP_UNAUTHORIZED:
            return
        # One repair round per request: the lease service refreshes under its
        # row lock, so a second token is the server's rotated answer.
        fresh = await self._resolve(force=True)
        if not fresh or fresh == bearer:
            return
        request.headers["Authorization"] = f"Bearer {fresh}"
        yield request
