"""Gitea, Forgejo, and Codeberg — the full read adapter.

FOUR PIECES, each conditional:

* ``summary`` — ``GET /api/v1/repos/{project}/pulls/{n}``: state, merged,
  draft, title, body, head/base refs and sha, author, timestamps.
* ``comments`` — ``.../issues/{n}/comments``: issue-thread comments (where
  the review-round convention lives for most PRs).
* ``reviews`` — ``.../pulls/{n}/reviews``: review submissions whose bodies
  carry the convention (bodies only; a bodyless approval carries nothing the
  round parser reads).
* ``ci`` — ``.../commits/{head_sha}/status``: the combined commit status for
  the PR's head commit.

AUTH HEADER. Gitea/Forgejo REST v1 accepts ``Authorization: token {token}``
across Gitea, Forgejo, and Codeberg (public and self-hosted).

PAGINATION. Unlike GitHub (where ``per_page=100`` returns 100 items on full
pages), Gitea/Forgejo servers clamp page size to ``MAX_RESPONSE_ITEMS``
(commonly 50) and emit ``Link: <...>; rel="next"`` whenever another page
exists. We pass ``limit=100`` and follow same-origin ``rel="next"`` links as
long as a page is non-empty, up to :data:`MAX_PAGES`. Cross-origin ``Link``
targets are rejected identically to ``github.py``/``gitlab.py`` so a hostile
proxy can never exfiltrate the auth token.

CI ACCOUNTING IS A MERGE GATE, NOT A BADGE. ``passed`` counts ONLY ``success``
statuses; ``failure`` and ``error`` count as ``failed``; ``pending`` counts
in-flight statuses; ``warning`` maps to ``neutral`` (never lifting ``passed``
or producing ``status="success"``). ``status="success"`` is published only
when every read status concluded ``success``.

SOFT PIECES. CI is the row's garnish, not its identity: a 404 or non-rate-limit
403 (commit statuses disabled or unreadable) degrades the CI piece to "not
fetched" and clears its stored validator rather than failing a refresh that
already has the summary and comments. Network and rate-limit errors propagate
so the service keeps stored CI and cools/backs off properly.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping

import httpx

from local_operator.async_http import tls_options
from local_operator.code_requests.adapters.base import (
    MAX_PAGES,
    Comment,
    FetchOutcome,
    ForgeHTTPError,
    epoch,
    merge_comments,
)

logger = logging.getLogger(__name__)

#: How long one HTTP exchange may take. Matches ``github.py``/``gitlab.py``.
_TIMEOUT_S = 15.0

#: Individual Gitea commit status strings (``CommitStatus.status``).
_PASS_STATUSES = frozenset({"success"})
_FAILURE_STATUSES = frozenset({"failure", "error"})
_PENDING_STATUSES = frozenset({"pending"})
#: Gitea's ``warning`` is settled and non-blocking, not a pass.
_NEUTRAL_STATUSES = frozenset({"warning"})


def api_base(host: str) -> str:
    """The REST v1 origin for ``host`` (gitea.com, codeberg.org, or self-hosted)."""
    return f"https://{host}/api/v1"


def _headers(token: str, validators: Mapping[str, str] | None = None) -> dict[str, str]:
    headers = {
        "Accept": "application/json",
        "User-Agent": "local-operator-code-requests",
        "Authorization": f"token {token}",
    }
    if validators:
        etag = validators.get("etag")
        last_modified = validators.get("last_modified")
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified
    return headers


def _validators(response: httpx.Response) -> dict[str, str]:
    """The validators a response offered, for the next conditional request."""
    out: dict[str, str] = {}
    etag = response.headers.get("etag")
    last_modified = response.headers.get("last-modified")
    if etag:
        out["etag"] = etag
    if last_modified:
        out["last_modified"] = last_modified
    return out


def _rate_pause(headers: Mapping[str, str]) -> tuple[float | None, float | None]:
    """``(reset_at, retry_after)`` from a rate-limit response, either optional."""
    reset_at: float | None = None
    for name in ("x-ratelimit-reset", "ratelimit-reset"):
        raw = headers.get(name)
        if not raw:
            continue
        try:
            reset_at = float(str(raw).strip())
            break
        except ValueError:
            continue
    retry_after: float | None = None
    try:
        retry_after = max(0.0, float(headers.get("retry-after") or ""))
    except ValueError:
        retry_after = None
    return reset_at, retry_after


def _is_rate_limit(response: httpx.Response) -> bool:
    code = response.status_code
    if code == 429:
        return True
    if code != 403:
        return False
    headers = response.headers
    return (
        str(headers.get("x-ratelimit-remaining") or "") == "0"
        or str(headers.get("ratelimit-remaining") or "") == "0"
        or "rate limit" in response.text[:2048].lower()
    )


def _raise_for_status(response: httpx.Response, piece: str) -> None:
    code = response.status_code
    if 200 <= code < 300:
        return
    if code == 401:
        raise ForgeHTTPError("unauthorized", piece, code)
    if _is_rate_limit(response):
        reset_at, retry_after = _rate_pause(response.headers)
        raise ForgeHTTPError(
            "rate_limited", piece, code, reset_at=reset_at, retry_after=retry_after
        )
    if code == 403:
        raise ForgeHTTPError("forbidden", piece, code)
    if code == 404:
        raise ForgeHTTPError("not_found", piece, code)
    if code >= 500:
        raise ForgeHTTPError("server", piece, code)
    raise ForgeHTTPError("http", piece, code)


def _origin_of(url: httpx.URL) -> tuple[str, str, int]:
    """``(scheme, host, port)`` — the pin a followed ``Link`` must match."""
    return (url.scheme, str(url.host or ""), int(url.port or 0))


def _next_link(response: httpx.Response) -> str | None:
    """The ``rel="next"`` URL from a ``Link`` header, or ``None``.

    Pinned to the response's own origin: a followed ``Link`` is a fresh request
    carrying the ``token`` header, so a cross-origin target must stop
    pagination rather than leak the credential.
    """
    link = response.headers.get("link")
    if not link:
        return None
    origin = _origin_of(response.request.url) if response.request is not None else None
    for part in link.split(","):
        if 'rel="next"' not in part.replace(" ", ""):
            continue
        target = part.split(";")[0].strip().strip("<>")
        if not target.startswith("http"):
            continue
        if origin is None or _origin_of(httpx.URL(target)) != origin:
            logger.warning("code-requests: ignored a rel=next page outside the API origin")
            return None
        return target
    return None


class GiteaAdapter:
    """The registry's ``gitea`` singleton (Gitea, Forgejo, Codeberg). Stateless."""

    kind: str = "gitea"
    full: bool = True
    pieces: tuple[str, ...] = ("summary", "comments", "reviews", "ci")

    # -- pure combiners (stored pieces -> normalised values) ---------------

    def state(self, pieces: Mapping[str, Any]) -> str:
        """``merged``/``closed``/``draft``/``open`` from the stored summary."""
        summary = pieces.get("summary")
        if not isinstance(summary, Mapping):
            return "open"
        if summary.get("merged"):
            return "merged"
        if str(summary.get("raw_state") or "open") == "closed":
            return "closed"
        if summary.get("draft"):
            return "draft"
        return "open"

    def ci(self, pieces: Mapping[str, Any]) -> dict[str, Any]:
        """The CI payload: ``{status, passed, failed, skipped, neutral, pending, total, url}``.

        Normalised from Gitea's combined commit status endpoint. ``passed``
        counts ONLY ``success`` statuses; ``failure``/``error`` count as
        ``failed``; ``pending`` counts in-flight statuses; ``warning`` counts
        as ``neutral`` (never lifting ``passed`` or reaching ``success``).
        Counters stay ``None`` when CI was not fetched or when a host reported
        an inconsistent count without individual status items.
        """
        raw = pieces.get("ci")
        base: dict[str, Any] = {
            "status": "unknown",
            "passed": None,
            "failed": None,
            "skipped": None,
            "neutral": None,
            "pending": None,
            "total": None,
            "url": None,
        }
        if not isinstance(raw, Mapping):
            return base
        base["url"] = raw.get("url")
        statuses = raw.get("statuses")
        combined_state = str(raw.get("state") or "").strip().lower()
        if not isinstance(statuses, list) or not statuses:
            if not raw.get("fetched"):
                return base
            total = raw.get("total")
            if isinstance(total, int) and not isinstance(total, bool) and total > 0:
                # Fetched with empty list yet positive total: inconsistent read.
                base["total"] = total
                return base
            if not combined_state or combined_state == "none":
                base.update(
                    status="none", passed=0, failed=0, skipped=0, neutral=0, pending=0, total=0
                )
                return base
            # Top-level combined state present with no individual items: keep
            # counters None (never fabricate counts) and map the state honestly.
            if combined_state in _FAILURE_STATUSES:
                base["status"] = "failure"
            elif combined_state in _PENDING_STATUSES:
                base["status"] = "pending"
            elif combined_state in _PASS_STATUSES:
                base["status"] = "success"
            elif combined_state in _NEUTRAL_STATUSES:
                base["status"] = "neutral"
            return base

        passed = failed = neutral = pending = 0
        skipped = 0
        unknown = False
        for item in statuses:
            if not isinstance(item, Mapping):
                unknown = True
                continue
            item_status = str(item.get("status") or "").strip().lower()
            if item_status in _FAILURE_STATUSES:
                failed += 1
            elif item_status in _PENDING_STATUSES:
                pending += 1
            elif item_status in _PASS_STATUSES:
                passed += 1
            elif item_status in _NEUTRAL_STATUSES:
                neutral += 1
            else:
                unknown = True

        raw_total = raw.get("total")
        total = (
            raw_total
            if isinstance(raw_total, int) and not isinstance(raw_total, bool)
            else len(statuses)
        )
        partial = total > len(statuses)
        if failed:
            status = "failure"
        elif pending:
            status = "pending"
        elif unknown or partial:
            status = "unknown"
        elif neutral:
            status = "neutral"
        else:
            status = "success"
        return {
            "status": status,
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "neutral": neutral,
            "pending": pending,
            "total": total,
            "url": base["url"],
        }

    def comments(self, pieces: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Issue comments and review bodies merged, oldest first, deduped by id."""
        groups: list[list[Mapping[str, Any]]] = []
        for name in ("comments", "reviews"):
            raw = pieces.get(name)
            if isinstance(raw, list):
                groups.append([item for item in raw if isinstance(item, Mapping)])
        return merge_comments([], groups)

    # -- fetch --------------------------------------------------------------

    async def fetch(
        self,
        ref: Any,
        validators: Mapping[str, Mapping[str, str]],
        token: str,
        *,
        stored: Mapping[str, Any] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> FetchOutcome:
        own_client = client is None
        http = client or httpx.AsyncClient(
            timeout=_TIMEOUT_S, follow_redirects=True, **tls_options()
        )
        outcome = FetchOutcome()
        base = api_base(ref.host)
        stored = stored or {}
        try:
            head_sha = ""
            stored_summary = stored.get("summary")
            if isinstance(stored_summary, Mapping):
                head_sha = str(stored_summary.get("head_sha") or "")
            summary = await self._fetch_summary(http, base, ref, validators, token, outcome)
            if summary is not None:
                head_sha = str(summary.get("head_sha") or head_sha)
            await self._fetch_list(
                http,
                base,
                f"/repos/{ref.project}/issues/{ref.number}/comments",
                "comments",
                "comment",
                validators,
                token,
                outcome,
            )
            await self._fetch_list(
                http,
                base,
                f"/repos/{ref.project}/pulls/{ref.number}/reviews",
                "reviews",
                "review",
                validators,
                token,
                outcome,
            )
            if head_sha:
                await self._fetch_ci(http, base, ref, head_sha, validators, token, outcome)
            return outcome
        finally:
            if own_client:
                await http.aclose()

    async def probe_pull(
        self, ref: Any, token: str, *, client: httpx.AsyncClient | None = None
    ) -> str:
        """Whether a ref's number is a pull request: one unconditional GET.

        Gitea shares the issue/PR sequence like GitHub, so 200 -> ``"pull"``,
        404 -> ``"issue"``, and auth/rate-limit outcomes raise
        :class:`ForgeHTTPError`.
        """
        url = f"{api_base(ref.host)}/repos/{ref.project}/pulls/{ref.number}"
        own_client = client is None
        http = client or httpx.AsyncClient(
            timeout=_TIMEOUT_S, follow_redirects=True, **tls_options()
        )
        try:
            response = await self._get(http, url, token, None)
            if response.status_code == 200:
                return "pull"
            if response.status_code == 404:
                return "issue"
            _raise_for_status(response, "shorthand")
            return "unknown"
        finally:
            if own_client:
                await http.aclose()

    async def _get(
        self,
        http: httpx.AsyncClient,
        url: str,
        token: str,
        validators: Mapping[str, str] | None,
    ) -> httpx.Response:
        try:
            return await http.get(url, headers=_headers(token, validators))
        except httpx.HTTPError as exc:
            raise ForgeHTTPError("network", url, None) from exc

    async def _fetch_summary(
        self,
        http: httpx.AsyncClient,
        base: str,
        ref: Any,
        validators: Mapping[str, Mapping[str, str]],
        token: str,
        outcome: FetchOutcome,
    ) -> dict[str, Any] | None:
        """The pulls/{n} piece. Returns the fresh summary, or ``None`` on 304."""
        url = f"{base}/repos/{ref.project}/pulls/{ref.number}"
        response = await self._get(http, url, token, validators.get("summary"))
        if response.status_code == 304:
            outcome.not_modified.add("summary")
            return None
        _raise_for_status(response, "summary")
        data = response.json()
        if not isinstance(data, Mapping):
            raise ForgeHTTPError("http", "summary", response.status_code, "unexpected body")
        raw_head = data.get("head")
        raw_base = data.get("base")
        raw_user = data.get("user")
        head: Mapping[str, Any] = raw_head if isinstance(raw_head, Mapping) else {}
        base_branch: Mapping[str, Any] = raw_base if isinstance(raw_base, Mapping) else {}
        user: Mapping[str, Any] = raw_user if isinstance(raw_user, Mapping) else {}
        summary = {
            "raw_state": str(data.get("state") or "open"),
            "merged": bool(data.get("merged")),
            "draft": bool(data.get("draft")),
            "title": str(data.get("title") or ""),
            "body": str(data.get("body") or ""),
            "head_sha": str(head.get("sha") or ""),
            "head_ref": str(head.get("ref") or ""),
            "base_ref": str(base_branch.get("ref") or ""),
            "author": str(user.get("login") or user.get("username") or ""),
            "created_at": epoch(data.get("created_at")),
            "updated_at": epoch(data.get("updated_at")),
        }
        outcome.pieces["summary"] = summary
        outcome.validators["summary"] = _validators(response)
        return summary

    async def _fetch_list(
        self,
        http: httpx.AsyncClient,
        base: str,
        path: str,
        piece: str,
        kind: str,
        validators: Mapping[str, Mapping[str, str]],
        token: str,
        outcome: FetchOutcome,
    ) -> None:
        """One paged comment list (issue comments or review bodies)."""
        separator = "&" if "?" in path else "?"
        url: str | None = f"{base}{path}{separator}limit=100"
        items: list[dict[str, Any]] = []
        first = True
        pages = 0
        while url and pages < MAX_PAGES:
            response = await self._get(http, url, token, validators.get(piece) if first else None)
            if response.status_code == 304 and first:
                outcome.not_modified.add(piece)
                return
            _raise_for_status(response, piece)
            payload = response.json()
            if not isinstance(payload, list):
                raise ForgeHTTPError("http", piece, response.status_code, "unexpected body")
            for item in payload:
                comment = self._one_comment(item, kind)
                if comment is not None:
                    items.append(comment)
            if first:
                outcome.validators[piece] = _validators(response)
            # Gitea clamps page size to server MAX_RESPONSE_ITEMS (commonly 50),
            # so any non-empty page with an origin-pinned rel="next" paginates
            # up to MAX_PAGES.
            url = _next_link(response) if payload else None
            first = False
            pages += 1
        outcome.pieces[piece] = items

    def _one_comment(self, item: Any, kind: str) -> dict[str, Any] | None:
        if not isinstance(item, Mapping):
            return None
        body = str(item.get("body") or "")
        if kind == "review" and not body.strip():
            # A bodyless approval carries nothing the round parser reads.
            return None
        created = (
            item.get("submitted_at") or item.get("created_at")
            if kind == "review"
            else item.get("created_at")
        )
        comment = Comment(
            id=f"{kind}:{item.get('id')}",
            created_at=epoch(created),
            body=body,
            url=str(item.get("html_url") or ""),
            source=kind,
        )
        return comment.to_payload()

    async def _fetch_ci(
        self,
        http: httpx.AsyncClient,
        base: str,
        ref: Any,
        head_sha: str,
        validators: Mapping[str, Mapping[str, str]],
        token: str,
        outcome: FetchOutcome,
    ) -> None:
        url = f"{base}/repos/{ref.project}/commits/{head_sha}/status"
        response = await self._get(http, url, token, validators.get("ci"))
        if response.status_code == 304:
            outcome.not_modified.add("ci")
            return
        if response.status_code == 404 or (
            response.status_code == 403 and not _is_rate_limit(response)
        ):
            # Commit statuses disabled or unreadable for this token. Degrade
            # softly and clear any stale validator so a later 304 cannot pin
            # the row on "not fetched".
            outcome.pieces["ci"] = {
                "fetched": False,
                "state": "",
                "statuses": [],
                "total": None,
                "url": None,
            }
            outcome.validators["ci"] = {}
            return
        _raise_for_status(response, "ci")
        data = response.json()
        if not isinstance(data, Mapping):
            raise ForgeHTTPError("http", "ci", response.status_code, "unexpected body")
        statuses_raw = data.get("statuses")
        statuses: list[dict[str, Any]] = []
        for item in statuses_raw if isinstance(statuses_raw, list) else []:
            if not isinstance(item, Mapping):
                continue
            statuses.append(
                {
                    "context": str(item.get("context") or ""),
                    "status": str(item.get("status") or item.get("state") or ""),
                }
            )
        raw_total = data.get("total_count")
        total = (
            int(raw_total)
            if isinstance(raw_total, int)
            and not isinstance(raw_total, bool)
            and raw_total >= len(statuses)
            else len(statuses)
        )
        outcome.pieces["ci"] = {
            "fetched": True,
            "state": str(data.get("state") or ""),
            "statuses": statuses,
            "total": total,
            "url": f"https://{ref.host}/{ref.project}/pulls/{ref.number}",
        }
        outcome.validators["ci"] = _validators(response)


#: The registry's singleton (``adapters/__init__.py`` imports this name).
ADAPTER = GiteaAdapter()
