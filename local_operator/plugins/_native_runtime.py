"""Shared runtime helpers for first-party native VirtualMcpServer plugins.

Centralizes safety policy checks (Decision A3), account/scope validation,
single-retry 401 refresh handling, upload path validation (up to 100 MiB),
human-readable approval prompt builders, and secret-safe tool result builders
so ``google_workspace.py`` and ``microsoft_365.py`` stay consistent.
"""

from __future__ import annotations

import mimetypes
import re
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx

from local_operator.harness.approval import ApprovalUnavailableError, ask_approval
from local_operator.harness.types import TextContent, ToolContext, ToolResult
from local_operator.mcp import redaction as mcp_redaction
from local_operator.plugins.accounts import (
    PluginAccountError,
    ResolvedPluginAccount,
    account_has_any_scope,
    plugin_id_for_auth_provider,
    resolve_account,
)
from local_operator.plugins.oauth import get_valid_access_token
from local_operator.plugins.store import BuiltinPluginState, PluginStore
from local_operator.providers.auth_store import (
    AuthStore,
    AuthStoreError,
    CredentialInvalidError,
)

MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MiB
MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024  # 20 MiB
PREVIEW_LIMIT = 240
API_HTTP_TIMEOUT_S = 30.0
UPLOAD_HTTP_TIMEOUT_S = 120.0

_WHITESPACE_RE = re.compile(r"\s+")


class PluginApiError(RuntimeError):
    """Structured API/auth/validation failure surfaced cleanly as a tool error."""

    def __init__(
        self, message: str, *, code: str = "api_error", status_code: int | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class UploadSource:
    """Validated file or inline-text payload ready for simple or chunked upload."""

    path: Path | None
    inline_bytes: bytes | None
    filename: str
    size: int
    mime_type: str

    def read_all(self) -> bytes:
        if self.inline_bytes is not None:
            return self.inline_bytes
        assert self.path is not None
        return self.path.read_bytes()

    def iter_chunks(self, chunk_size: int) -> Iterable[tuple[int, int, bytes]]:
        """Yield ``(start_offset, end_offset_inclusive, data)`` byte chunks."""
        if self.size == 0:
            return
        if self.inline_bytes is not None:
            offset = 0
            while offset < self.size:
                chunk = self.inline_bytes[offset : offset + chunk_size]
                yield offset, offset + len(chunk) - 1, chunk
                offset += len(chunk)
            return
        assert self.path is not None
        offset = 0
        with self.path.open("rb") as handle:
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                yield offset, offset + len(chunk) - 1, chunk
                offset += len(chunk)


def format_byte_size(num_bytes: int) -> str:
    """Format byte size for human-readable approval prompts and file listings."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KiB ({num_bytes:,} bytes)"
    return f"{num_bytes / (1024 * 1024):.2f} MiB ({num_bytes:,} bytes)"


def truncate_preview(text: str | None, limit: int = PREVIEW_LIMIT) -> str:
    """Collapse whitespace and truncate a body/message preview to ``limit`` chars."""
    if not text:
        return "(empty)"
    compact = _WHITESPACE_RE.sub(" ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: max(limit - 3, 1)].rstrip() + "..."


def normalize_recipients(raw: Any) -> list[str]:
    """Normalize string or list email recipient inputs into a clean list."""
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = re.split(r"[,;]", raw)
        return [p.strip() for p in parts if p.strip()]
    if isinstance(raw, (list, tuple)):
        out: list[str] = []
        for item in raw:
            if isinstance(item, str):
                for sub in re.split(r"[,;]", item):
                    cleaned = sub.strip()
                    if cleaned:
                        out.append(cleaned)
        return out
    return []


def scrub_text(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Scrub registered credentials plus any explicit transient secrets."""
    cleaned = mcp_redaction.scrub(text)
    for secret in extra_secrets:
        if secret and secret in cleaned:
            cleaned = cleaned.replace(secret, "[redacted]")
    return cleaned


def tool_ok(
    tool_call_id: str,
    tool_name: str,
    text: str,
    *,
    details: dict[str, Any] | None = None,
) -> ToolResult:
    return ToolResult(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        content=[TextContent(text=scrub_text(text))],
        details=details,
        is_error=False,
    )


def tool_err(
    tool_call_id: str,
    tool_name: str,
    message: str,
    *,
    details: dict[str, Any] | None = None,
    extra_secrets: Sequence[str] = (),
) -> ToolResult:
    return ToolResult(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        content=[TextContent(text=scrub_text(message, extra_secrets=extra_secrets))],
        details=details,
        is_error=True,
    )


def load_builtin_safety_settings(
    plugin_id: str,
    config_root: Path | None,
) -> BuiltinPluginState:
    """Load persisted safety settings for a built-in plugin (Decision A3 defaults)."""
    state = PluginStore(config_root).load_state()
    return state.builtins.get(plugin_id) or BuiltinPluginState()


async def enforce_send_safety_policy(
    plugin_id: str,
    *,
    tool_name: str,
    approval_text: str,
    context: ToolContext | None,
    config_root: Path | None,
) -> str | None:
    """Enforce opt-in ``allow_unattended_send`` and ``confirm_before_send`` settings.

    By default (Decision A3), ``confirm_before_send=False`` and
    ``allow_unattended_send=True`` so Local Operator's standard approval mode
    governs exec-tier sends/shares. Users who opt into stricter guards in
    ``plugins.json`` get fail-closed enforcement here.
    """
    settings = load_builtin_safety_settings(plugin_id, config_root)
    job_id = getattr(context, "job_id", None) if context is not None else None
    ancestors = getattr(context, "ancestor_session_ids", ()) if context is not None else ()
    is_unattended = job_id is not None or bool(ancestors)

    if not settings.allow_unattended_send and is_unattended:
        return (
            f"Refused: unattended/background sends are disabled for {plugin_id} "
            "(allow_unattended_send=false). Run this action in an interactive foreground "
            "session or enable allow_unattended_send in plugin settings."
        )

    if settings.confirm_before_send:
        gate = (
            getattr(context, "person_approval", None) or getattr(context, "request_approval", None)
            if context is not None
            else None
        )
        if gate is None:
            return (
                f"Refused: {plugin_id} has confirm_before_send enabled, and no interactive "
                "approval gate is available on this run. Nothing was sent."
            )
        try:
            approved = await ask_approval(gate, tool_name, approval_text, job_id)
        except ApprovalUnavailableError as exc:
            return (
                f"Refused: {plugin_id} requires interactive confirmation "
                f"({exc.reason}). Nothing was sent."
            )
        if not approved:
            return f"Operator declined {tool_name} confirmation. Nothing was sent."

    return None


def resolve_account_tag_best_effort(
    auth_provider: str,
    account_arg: Any,
    *,
    config_root: Path | None,
    auth_store: AuthStore | None,
) -> str:
    """Best-effort account label for synchronous ``describe_approval`` prompts."""
    selector = (
        str(account_arg).strip() if isinstance(account_arg, str) and account_arg.strip() else None
    )
    try:
        resolved = resolve_account(
            auth_provider,
            selector,
            require_explicit_when_multiple=False,
            config_root=config_root,
            auth_store=auth_store,
        )
        return resolved.summary.display_tag
    except PluginAccountError:
        if selector:
            return selector
        return "default account"


def describe_email_approval(
    *,
    action: str,
    from_account: str,
    to: Sequence[str] = (),
    cc: Sequence[str] = (),
    bcc: Sequence[str] = (),
    subject: str | None = None,
    attachments: Sequence[str] = (),
    body: str | None = None,
    extra_lines: Sequence[str] = (),
) -> str:
    """Build a rich human-readable approval prompt for email drafts/sends/replies."""
    lines = [f"{action}", f"From: {from_account}"]
    if to:
        lines.append(f"To: {', '.join(to)}")
    if cc:
        lines.append(f"CC: {', '.join(cc)}")
    if bcc:
        lines.append(f"BCC: {', '.join(bcc)}")
    if subject is not None:
        lines.append(f"Subject: {subject or '(no subject)'}")
    if attachments:
        names = ", ".join(Path(p).name for p in attachments)
        lines.append(f"Attachments ({len(attachments)}): {names}")
    for line in extra_lines:
        if line:
            lines.append(line)
    if body is not None:
        lines.append(f"Preview: {truncate_preview(body)}")
    return "\n".join(lines)


def describe_upload_approval(
    *,
    service: str,
    account_tag: str,
    file_path: str | None,
    content: str | None,
    target_name: str | None,
    target_folder: str | None,
    cwd: str,
) -> str:
    """Build a rich human-readable approval prompt for Drive/OneDrive uploads."""
    lines = [f"Upload file to {service}", f"Account: {account_tag}"]
    if file_path:
        raw_path = Path(file_path).expanduser()
        candidate = raw_path if raw_path.is_absolute() else (Path(cwd) / raw_path)
        size_note = "file not found"
        try:
            if candidate.is_file():
                size_note = format_byte_size(candidate.stat().st_size)
            elif candidate.is_dir():
                size_note = "directory (invalid)"
        except OSError:
            size_note = "unreadable"
        lines.append(f"Local file: {candidate} ({size_note})")
        effective_name = target_name or candidate.name
    elif content is not None:
        raw_bytes = content.encode("utf-8")
        lines.append(f"Inline content: {format_byte_size(len(raw_bytes))}")
        effective_name = target_name or "untitled.txt"
    else:
        lines.append("Source: (missing)")
        effective_name = target_name or "(unnamed)"
    lines.append(f"Target filename: {effective_name}")
    lines.append(f"Target folder: {target_folder or 'root'}")
    return "\n".join(lines)


def _resolve_local_file_path(
    raw_path: str,
    *,
    cwd: str,
    confinement_root: str | None,
) -> Path:
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = Path(cwd).expanduser() / candidate
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise PluginApiError(
            f"Could not resolve file path {raw_path!r}: {exc}", code="invalid_path"
        ) from exc

    if confinement_root:
        root = Path(confinement_root).expanduser().resolve()
        if resolved != root and not resolved.is_relative_to(root):
            raise PluginApiError(
                f"File path {raw_path!r} is outside the active session confinement root.",
                code="confinement_violation",
            )
    if not resolved.exists():
        raise PluginApiError(f"Local file not found: {resolved}", code="not_found")
    if resolved.is_dir():
        raise PluginApiError(
            f"Expected a file to upload, but {resolved} is a directory.",
            code="invalid_path",
        )
    if not resolved.is_file():
        raise PluginApiError(f"Path is not a regular file: {resolved}", code="invalid_path")
    return resolved


def resolve_upload_source(
    *,
    file_path: str | None,
    content: str | None,
    name: str | None,
    mime_type: str | None,
    cwd: str,
    confinement_root: str | None = None,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> UploadSource:
    """Validate and prepare either a local file or inline text for cloud upload."""
    has_path = isinstance(file_path, str) and bool(file_path.strip())
    has_content = content is not None

    if has_path and has_content:
        raise PluginApiError(
            "Provide either `file_path` or `content`, not both.",
            code="invalid_args",
        )
    if not has_path and not has_content:
        raise PluginApiError(
            "Provide either a local `file_path` or inline `content` to upload.",
            code="invalid_args",
        )

    if has_path:
        assert file_path is not None
        resolved = _resolve_local_file_path(
            file_path.strip(),
            cwd=cwd,
            confinement_root=confinement_root,
        )
        size = resolved.stat().st_size
        if size > max_bytes:
            raise PluginApiError(
                f"File {resolved.name!r} is {format_byte_size(size)}, exceeding the "
                f"{format_byte_size(max_bytes)} upload limit.",
                code="file_too_large",
            )
        filename = (name or resolved.name).strip()
        if not filename:
            raise PluginApiError("Upload filename must be non-empty.", code="invalid_args")
        detected_mime = mime_type or mimetypes.guess_type(filename)[0] or "application/octet-stream"
        return UploadSource(
            path=resolved,
            inline_bytes=None,
            filename=filename,
            size=size,
            mime_type=detected_mime,
        )

    assert content is not None
    raw_bytes = content.encode("utf-8")
    if len(raw_bytes) > max_bytes:
        raise PluginApiError(
            f"Inline content is {format_byte_size(len(raw_bytes))}, exceeding the "
            f"{format_byte_size(max_bytes)} upload limit.",
            code="file_too_large",
        )
    filename = (name or "").strip()
    if not filename:
        raise PluginApiError(
            "When uploading inline `content`, provide a target `name` (e.g. 'notes.txt').",
            code="invalid_args",
        )
    detected_mime = mime_type or mimetypes.guess_type(filename)[0] or "text/plain"
    return UploadSource(
        path=None,
        inline_bytes=raw_bytes,
        filename=filename,
        size=len(raw_bytes),
        mime_type=detected_mime,
    )


def resolve_attachment_files(
    paths: Sequence[str] | None,
    *,
    cwd: str,
    confinement_root: str | None = None,
    max_total_bytes: int = MAX_ATTACHMENT_BYTES,
) -> list[tuple[str, str, bytes]]:
    """Read and validate local email attachments."""
    if not paths:
        return []
    attachments: list[tuple[str, str, bytes]] = []
    total = 0
    for raw in paths:
        if not isinstance(raw, str) or not raw.strip():
            continue
        resolved = _resolve_local_file_path(raw.strip(), cwd=cwd, confinement_root=confinement_root)
        size = resolved.stat().st_size
        total += size
        if total > max_total_bytes:
            raise PluginApiError(
                f"Total attachment size ({format_byte_size(total)}) exceeds the "
                f"{format_byte_size(max_total_bytes)} limit.",
                code="file_too_large",
            )
        mime = mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
        attachments.append((resolved.name, mime, resolved.read_bytes()))
    return attachments


def check_required_scope(
    resolved: ResolvedPluginAccount,
    *,
    acceptable_scopes: Sequence[str],
    missing_bundle: str,
) -> None:
    """Verify the target account holds at least one required scope before API I/O."""
    if account_has_any_scope(resolved.summary, acceptable_scopes):
        return
    plugin_id = resolved.summary.plugin_id
    raise PluginApiError(
        f"Account {resolved.summary.display_tag} is missing required permission bundle "
        f"'{missing_bundle}' for this action. Upgrade scopes in /plugins or run "
        f"`lop plugins auth {plugin_id} add --bundles {missing_bundle}` and sign in with "
        f"{resolved.summary.email}.",
        code="missing_scope",
    )


async def request_with_auth_retry(
    *,
    auth_provider: str,
    resolved: ResolvedPluginAccount,
    request_fn: Callable[[str], Awaitable[httpx.Response]],
    missing_bundle: str,
    config_root: Path | None,
    auth_store: AuthStore | None,
) -> httpx.Response:
    """Execute an API call with a single forced-refresh retry on HTTP 401.

    Translates expired/revoked grants into actionable ``needs_reauth`` errors
    naming the exact account and translates insufficient-scope 403s into
    actionable bundle upgrade instructions.
    """
    plugin_id = plugin_id_for_auth_provider(auth_provider)
    account_id = resolved.summary.account_id
    account_tag = resolved.summary.display_tag

    if resolved.summary.status == "needs_reauth":
        raise PluginApiError(
            f"Account {account_tag} needs re-authentication ({plugin_id}). "
            f"Reconnect it via /plugins or `lop plugins auth {plugin_id} add`.",
            code="needs_reauth",
            status_code=401,
        )

    try:
        token = await get_valid_access_token(
            auth_provider,
            account_id,
            config_root=config_root,
            auth_store=auth_store,
        )
    except CredentialInvalidError as exc:
        raise PluginApiError(
            f"Account {account_tag} needs re-authentication: {scrub_text(str(exc))}. "
            f"Reconnect it via /plugins or `lop plugins auth {plugin_id} add`.",
            code="needs_reauth",
            status_code=401,
        ) from exc
    except AuthStoreError as exc:
        raise PluginApiError(
            f"Could not refresh OAuth token for {account_tag}: {scrub_text(str(exc))}",
            code="auth_error",
        ) from exc

    tokens_seen = [token]
    try:
        response = await request_fn(token)
    except httpx.HTTPError as exc:
        raise PluginApiError(
            scrub_text(
                f"Network error calling {plugin_id} API for {account_tag}: {type(exc).__name__}",
                extra_secrets=tokens_seen,
            ),
            code="network_error",
        ) from exc

    if response.status_code == 401:
        try:
            fresh_token = await get_valid_access_token(
                auth_provider,
                account_id,
                force_refresh=True,
                stale_access_token=token,
                config_root=config_root,
                auth_store=auth_store,
            )
            tokens_seen.append(fresh_token)
        except CredentialInvalidError as exc:
            raise PluginApiError(
                f"Account {account_tag} needs re-authentication: {scrub_text(str(exc))}. "
                f"Reconnect it via /plugins or `lop plugins auth {plugin_id} add`.",
                code="needs_reauth",
                status_code=401,
            ) from exc
        except AuthStoreError as exc:
            raise PluginApiError(
                f"OAuth token refresh failed for {account_tag}: {scrub_text(str(exc))}",
                code="needs_reauth",
                status_code=401,
            ) from exc

        try:
            response = await request_fn(fresh_token)
        except httpx.HTTPError as exc:
            raise PluginApiError(
                scrub_text(
                    f"Network error retrying {plugin_id} API for {account_tag}: "
                    f"{type(exc).__name__}",
                    extra_secrets=tokens_seen,
                ),
                code="network_error",
            ) from exc

    if response.status_code == 401:
        raise PluginApiError(
            f"Account {account_tag} returned HTTP 401 Unauthorized after token refresh "
            f"(status: needs_reauth). Reconnect this account via /plugins or "
            f"`lop plugins auth {plugin_id} add`.",
            code="needs_reauth",
            status_code=401,
        )

    if response.status_code == 403:
        detail = _extract_api_error_detail(response, extra_secrets=tokens_seen)
        lowered = detail.lower()
        if any(
            hint in lowered
            for hint in (
                "insufficient",
                "scope",
                "permission",
                "accessdenied",
                "access_denied",
                "authorization_requestdenied",
                "forbidden",
            )
        ):
            raise PluginApiError(
                f"Permission denied for {account_tag} (HTTP 403): {detail}. "
                f"Ensure scope bundle '{missing_bundle}' is granted via /plugins or "
                f"`lop plugins auth {plugin_id} add --bundles {missing_bundle}`.",
                code="insufficient_permissions",
                status_code=403,
            )
        raise PluginApiError(
            f"{plugin_id} API refused request for {account_tag} (HTTP 403): {detail}",
            code="forbidden",
            status_code=403,
        )

    if response.status_code >= 400:
        detail = _extract_api_error_detail(response, extra_secrets=tokens_seen)
        raise PluginApiError(
            f"{plugin_id} API error for {account_tag} (HTTP {response.status_code}): {detail}",
            code="api_error",
            status_code=response.status_code,
        )

    return response


def _extract_api_error_detail(
    response: httpx.Response,
    *,
    extra_secrets: Sequence[str] = (),
) -> str:
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("code") or err.get("status")
            if isinstance(msg, str) and msg.strip():
                return scrub_text(msg.strip()[:400], extra_secrets=extra_secrets)
        elif isinstance(err, str) and err.strip():
            desc = payload.get("error_description")
            combined = f"{err}: {desc}" if isinstance(desc, str) and desc.strip() else err
            return scrub_text(combined[:400], extra_secrets=extra_secrets)
    raw = (response.text or "").strip()
    if raw:
        return scrub_text(raw[:400], extra_secrets=extra_secrets)
    return f"HTTP {response.status_code}"


class _SimpleHtmlTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in ("script", "style"):
            self._skip_depth += 1
        elif low in ("br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4"):
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in ("script", "style") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def text(self) -> str:
        raw = "".join(self._parts)
        lines = [line.strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def strip_html_basic(html: str) -> str:
    """Convert HTML email bodies to compact readable plain text using stdlib."""
    parser = _SimpleHtmlTextExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # noqa: BLE001 — tolerate malformed HTML emails
        return html
    return parser.text()
