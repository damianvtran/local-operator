"""Built-in native Google Workspace plugin (VirtualMcpServer).

Talks directly to Google REST APIs (Gmail v1, Calendar v3, Drive v3) over
``httpx.AsyncClient`` with zero heavy SDK dependencies and zero subprocesses.
Supports parallel multi-account sign-ins stored in ``auth.db`` under
``"plugin:google-workspace"``, modular scope bundles, granular approval tiers,
and resumable chunked Drive uploads up to 100 MiB.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import secrets
from collections.abc import Awaitable, Callable, Sequence
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx

from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    AgentToolUpdate,
    ToolContext,
    ToolResult,
)
from local_operator.mcp.virtual import VirtualMcpToolDescriptor, VirtualServerStatus
from local_operator.plugins._native_runtime import (
    API_HTTP_TIMEOUT_S,
    MAX_UPLOAD_BYTES,
    UPLOAD_HTTP_TIMEOUT_S,
    PluginApiError,
    check_required_scope,
    describe_email_approval,
    describe_upload_approval,
    enforce_send_safety_policy,
    format_byte_size,
    normalize_recipients,
    normalize_string_list,
    request_with_auth_retry,
    resolve_account_tag_best_effort,
    resolve_attachment_files,
    resolve_upload_source,
    sanitize_approval_line,
    strip_html_basic,
    tool_err,
    tool_ok,
    truncate_preview,
    validate_header_value,
    validate_mime_type,
    validate_path_segment,
    validate_recipients,
)
from local_operator.plugins.accounts import (
    GOOGLE_WORKSPACE_AUTH_PROVIDER,
    GOOGLE_WORKSPACE_PLUGIN_ID,
    PluginAccountError,
    ResolvedPluginAccount,
    format_account_header,
    list_accounts,
    resolve_account,
)
from local_operator.providers.auth_store import AuthStore

GMAIL_API_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"
CALENDAR_API_BASE = "https://www.googleapis.com/calendar/v3"
DRIVE_API_BASE = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD_BASE = "https://www.googleapis.com/upload/drive/v3"

DRIVE_SIMPLE_UPLOAD_LIMIT = 5 * 1024 * 1024  # 5 MiB multipart threshold
DRIVE_RESUMABLE_CHUNK_BYTES = 2 * 1024 * 1024  # 2 MiB (multiple of 256 KiB)
DRIVE_READ_HARD_MAX_BYTES = 5 * 1024 * 1024

_GOOGLE_EXPORT_MIMES: dict[str, str] = {
    "application/vnd.google-apps.document": "text/plain",
    "application/vnd.google-apps.spreadsheet": "text/csv",
    "application/vnd.google-apps.presentation": "text/plain",
    "application/vnd.google-apps.drawing": "image/svg+xml",
}

# Acceptable OAuth scopes per capability group
_SCOPES_GMAIL_READ = (
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.modify",
    "https://mail.google.com/",
)
_SCOPES_GMAIL_DRAFT = (
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.modify",
    "https://mail.google.com/",
)
_SCOPES_GMAIL_MODIFY = (
    "https://www.googleapis.com/auth/gmail.modify",
    "https://mail.google.com/",
)
_SCOPES_GMAIL_SEND = (
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/gmail.modify",
    "https://mail.google.com/",
)
_SCOPES_CALENDAR_READ = (
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/calendar",
)
_SCOPES_CALENDAR_WRITE = (
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/calendar",
)
_SCOPES_DRIVE_READ = (
    "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/drive.file",
)
_SCOPES_DRIVE_WRITE = (
    "https://www.googleapis.com/auth/drive.file",
    "https://www.googleapis.com/auth/drive",
)


_DRIVE_RAW_QUERY_RE = re.compile(
    r"(?:"
    r"\b(?:name|fullText|mimeType|trashed|starred|sharedWithMe|modifiedTime|"
    r"createdTime|viewedByMeTime|visibility|shortcutDetails\.targetId)\s*"
    r"(?:=|!=|<=|>=|<|>|\bcontains\b)"
    r"|\bin\s+(?:parents|owners|writers|readers)\b"
    r"|\b(?:properties|appProperties)\s+has\s*\{"
    r")"
)


def _q(segment: Any, *, field_name: str = "id") -> str:
    return validate_path_segment(segment, field_name=field_name)


def _validate_calendar_id(raw: Any) -> tuple[str, str]:
    """Return ``(display_id, encoded_segment)`` for a calendar_id defaulting to 'primary'."""
    if raw is None or (isinstance(raw, str) and raw == ""):
        return "primary", "primary"
    encoded = _q(raw, field_name="calendar_id")
    return str(raw).strip(), encoded


def _validate_drive_upload_uri(url: str) -> str:
    """Ensure a Drive resumable upload Location header stays on trusted googleapis.com HTTPS."""
    raw = url.strip()
    parsed = urlsplit(raw)
    if parsed.scheme != "https":
        raise PluginApiError(
            "Refused Google Drive resumable upload URI: only https:// is allowed.",
            code="unsafe_url",
        )
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise PluginApiError(
            "Refused Google Drive resumable upload URI containing embedded credentials.",
            code="unsafe_url",
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise PluginApiError(
            "Refused Google Drive resumable upload URI with invalid port.",
            code="unsafe_url",
        ) from exc
    if port is not None and port != 443:
        raise PluginApiError(
            "Refused Google Drive resumable upload URI with non-standard port.",
            code="unsafe_url",
        )
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    suffix = ".googleapis.com"
    is_googleapis = host == "www.googleapis.com" or (
        host.endswith(suffix)
        and len(host) > len(suffix)
        and not host[: -len(suffix)].startswith(".")
        and not host[: -len(suffix)].endswith(".")
    )
    if not is_googleapis:
        raise PluginApiError(
            f"Refused Google Drive resumable upload URI targeting untrusted host {host!r}.",
            code="unsafe_url",
        )
    return raw


def _format_approval_list(raw: Any) -> str:
    if raw is None:
        return "none"
    if isinstance(raw, str):
        cleaned = sanitize_approval_line(raw)
        return cleaned or "none"
    if isinstance(raw, (list, tuple)):
        items = [sanitize_approval_line(x) for x in raw if sanitize_approval_line(x)]
        return ", ".join(items) if items else "none"
    return sanitize_approval_line(raw) or "none"


def _escape_drive_q_literal(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _b64url_decode(data: str) -> bytes:
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def _extract_gmail_headers(payload: dict[str, Any]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for item in payload.get("headers") or []:
        if isinstance(item, dict):
            name = str(item.get("name") or "").strip().lower()
            if name and name not in headers:
                headers[name] = str(item.get("value") or "").strip()
    return headers


def _extract_gmail_body_and_attachments(
    payload: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    plain_parts: list[str] = []
    html_parts: list[str] = []
    attachments: list[dict[str, Any]] = []

    def _walk(part: dict[str, Any]) -> None:
        mime = str(part.get("mimeType") or "").lower()
        filename = str(part.get("filename") or "").strip()
        raw_body = part.get("body")
        body: dict[str, Any] = raw_body if isinstance(raw_body, dict) else {}
        if filename:
            attachments.append(
                {
                    "filename": filename,
                    "mime_type": mime,
                    "size": body.get("size", 0),
                    "attachment_id": body.get("attachmentId"),
                }
            )
        raw_data = body.get("data")
        if isinstance(raw_data, str) and raw_data and not filename:
            try:
                decoded = _b64url_decode(raw_data).decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                decoded = ""
            if decoded:
                if mime == "text/plain":
                    plain_parts.append(decoded)
                elif mime == "text/html":
                    html_parts.append(decoded)
        for child in part.get("parts") or []:
            if isinstance(child, dict):
                _walk(child)

    _walk(payload)
    if plain_parts:
        return "\n".join(plain_parts).strip(), attachments
    if html_parts:
        return strip_html_basic("\n".join(html_parts)), attachments
    return "", attachments


def _build_mime_raw(
    *,
    to: Sequence[str],
    subject: str,
    body: str,
    cc: Sequence[str] = (),
    bcc: Sequence[str] = (),
    html: bool = False,
    reply_to_message_id: str | None = None,
    attachments: Sequence[tuple[str, str, bytes]] = (),
) -> str:
    msg = EmailMessage()
    msg["To"] = ", ".join(to)
    if cc:
        msg["Cc"] = ", ".join(cc)
    if bcc:
        msg["Bcc"] = ", ".join(bcc)
    msg["Subject"] = subject
    if reply_to_message_id:
        ref = reply_to_message_id.strip()
        if not (ref.startswith("<") and ref.endswith(">")):
            ref = f"<{ref}>"
        msg["In-Reply-To"] = ref
        msg["References"] = ref

    if html:
        msg.set_content(strip_html_basic(body))
        msg.add_alternative(body, subtype="html")
    else:
        msg.set_content(body)

    for filename, mime_type, raw_bytes in attachments:
        maintype, _, subtype = mime_type.partition("/")
        if not maintype or not subtype:
            maintype, subtype = "application", "octet-stream"
        msg.add_attachment(raw_bytes, maintype=maintype, subtype=subtype, filename=filename)

    return base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")


def _format_calendar_time(
    value: str, *, all_day: bool, timezone_name: str | None
) -> dict[str, str]:
    cleaned = value.strip()
    if all_day or (len(cleaned) == 10 and cleaned[4:5] == "-" and cleaned[7:8] == "-"):
        return {"date": cleaned[:10]}
    out: dict[str, str] = {"dateTime": cleaned}
    if timezone_name:
        out["timeZone"] = timezone_name.strip()
    return out


def _has_attendees(args: dict[str, Any]) -> bool:
    raw = args.get("attendees")
    if isinstance(raw, list):
        return any(isinstance(x, str) and x.strip() for x in raw)
    if isinstance(raw, str):
        return bool(raw.strip())
    return False


def _calendar_approval_tier(args: dict[str, Any]) -> Literal["read", "write", "exec"]:
    return "exec" if _has_attendees(args) else "write"


class GoogleWorkspaceVirtualServer:
    """In-process ``VirtualMcpServer`` exposing Gmail, Google Calendar, and Google Drive."""

    name: str = GOOGLE_WORKSPACE_PLUGIN_ID

    def __init__(
        self,
        *,
        config_root: Path | None = None,
        auth_store: AuthStore | None = None,
        http_client: httpx.AsyncClient | None = None,
        resumable_threshold_bytes: int = DRIVE_SIMPLE_UPLOAD_LIMIT,
        resumable_chunk_bytes: int = DRIVE_RESUMABLE_CHUNK_BYTES,
    ) -> None:
        self._config_root = config_root
        self._auth_store = auth_store
        self._http_client = http_client
        self._resumable_threshold_bytes = resumable_threshold_bytes
        self._resumable_chunk_bytes = resumable_chunk_bytes

    @property
    def config_root(self) -> Path | None:
        """The profile whose settings and grants govern this instance."""
        return self._config_root

    def status(self) -> VirtualServerStatus:
        """Compute synchronous status from ``auth.db`` without network I/O."""
        accounts = list_accounts(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            config_root=self._config_root,
            auth_store=self._auth_store,
        )
        if any(acct.status == "connected" for acct in accounts):
            return "connected"
        return "auth-required"

    def _account_tag(self, args: dict[str, Any]) -> str:
        return resolve_account_tag_best_effort(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            args.get("account"),
            config_root=self._config_root,
            auth_store=self._auth_store,
        )

    async def _api_call(
        self,
        resolved: ResolvedPluginAccount,
        *,
        method: str,
        url: str,
        missing_bundle: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float = API_HTTP_TIMEOUT_S,
    ) -> httpx.Response:
        async def _send(token: str) -> httpx.Response:
            req_headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
            if headers:
                req_headers.update(headers)
            if self._http_client is not None:
                return await self._http_client.request(
                    method,
                    url,
                    params=params,
                    json=json_body,
                    content=content,
                    headers=req_headers,
                    follow_redirects=False,
                )
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                return await client.request(
                    method,
                    url,
                    params=params,
                    json=json_body,
                    content=content,
                    headers=req_headers,
                    follow_redirects=False,
                )

        return await request_with_auth_retry(
            auth_provider=GOOGLE_WORKSPACE_AUTH_PROVIDER,
            resolved=resolved,
            request_fn=_send,
            missing_bundle=missing_bundle,
            config_root=self._config_root,
            auth_store=self._auth_store,
        )

    def _resolve_and_check_scope(
        self,
        args: dict[str, Any],
        *,
        acceptable_scopes: Sequence[str],
        missing_bundle: str,
        require_explicit_when_multiple: bool = False,
    ) -> ResolvedPluginAccount:
        resolved = resolve_account(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            args.get("account") if isinstance(args.get("account"), str) else None,
            require_explicit_when_multiple=require_explicit_when_multiple,
            config_root=self._config_root,
            auth_store=self._auth_store,
        )
        check_required_scope(
            resolved,
            acceptable_scopes=acceptable_scopes,
            missing_bundle=missing_bundle,
        )
        return resolved

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    async def _list_accounts(
        self, _args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        accounts = list_accounts(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            config_root=self._config_root,
            auth_store=self._auth_store,
        )
        if not accounts:
            return (
                "No Google Workspace accounts are currently connected. Sign in via /plugins or "
                "`lop plugins auth google-workspace add`.",
                {"accounts": []},
            )
        lines = [f"Connected Google Workspace accounts ({len(accounts)}):"]
        for acct in accounts:
            default_mark = " [default]" if acct.is_default else ""
            bundles = ", ".join(acct.bundles) if acct.bundles else "none"
            lines.append(
                f"- {acct.display_tag}{default_mark} | id={acct.account_id} | "
                f"type={acct.account_type} | status={acct.status} | bundles={bundles}"
            )
        return "\n".join(lines), {"accounts": [a.model_dump(mode="json") for a in accounts]}

    async def _gmail_search(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_GMAIL_READ, missing_bundle="gmail_read_draft"
        )
        query = str(args.get("query") or "").strip()
        max_results = max(1, min(int(args.get("max_results") or 10), 50))
        params: dict[str, Any] = {"maxResults": max_results}
        if query:
            params["q"] = query
        if args.get("include_spam_trash"):
            params["includeSpamTrash"] = "true"
        label_ids = normalize_string_list(args.get("label_ids"), field_name="label_ids")
        if label_ids:
            params["labelIds"] = label_ids

        resp = await self._api_call(
            resolved,
            method="GET",
            url=f"{GMAIL_API_BASE}/messages",
            params=params,
            missing_bundle="gmail_read_draft",
        )
        payload = resp.json()
        raw_refs = payload.get("messages") or []
        header = format_account_header(resolved)
        if not raw_refs:
            return (
                f"{header}\nNo Gmail messages matched query {query!r}.",
                {"account": resolved.summary.account_id, "messages": []},
            )

        sem = asyncio.Semaphore(5)

        async def _fetch_meta(msg_ref: dict[str, Any]) -> dict[str, Any]:
            mid = str(msg_ref.get("id") or "")
            mid_seg = _q(mid, field_name="message_id")
            async with sem:
                detail_resp = await self._api_call(
                    resolved,
                    method="GET",
                    url=f"{GMAIL_API_BASE}/messages/{mid_seg}",
                    params={
                        "format": "metadata",
                        "metadataHeaders": ["From", "To", "Subject", "Date"],
                    },
                    missing_bundle="gmail_read_draft",
                )
            msg_data = detail_resp.json()
            hdrs = _extract_gmail_headers(msg_data.get("payload") or {})
            return {
                "id": msg_data.get("id", mid),
                "thread_id": msg_data.get("threadId", msg_ref.get("threadId", "")),
                "from": hdrs.get("from", ""),
                "to": hdrs.get("to", ""),
                "subject": hdrs.get("subject", "(no subject)"),
                "date": hdrs.get("date", ""),
                "label_ids": msg_data.get("labelIds") or [],
                "snippet": msg_data.get("snippet", ""),
            }

        messages = await asyncio.gather(*(_fetch_meta(ref) for ref in raw_refs[:max_results]))
        lines = [header, f"Found {len(messages)} message(s):"]
        for m in messages:
            lines.append(
                f"- [{m['id']}] {m['subject']} | From: {m['from']} | Date: {m['date']}\n"
                f"  Thread: {m['thread_id']} | Snippet: {truncate_preview(m['snippet'], 160)}"
            )
        return "\n".join(lines), {"account": resolved.summary.account_id, "messages": messages}

    async def _gmail_get_message(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_GMAIL_READ, missing_bundle="gmail_read_draft"
        )
        message_id_seg = _q(args.get("message_id"), field_name="message_id")
        message_id = str(args["message_id"]).strip()
        max_chars = max(500, min(int(args.get("max_body_chars") or 20000), 100000))

        resp = await self._api_call(
            resolved,
            method="GET",
            url=f"{GMAIL_API_BASE}/messages/{message_id_seg}",
            params={"format": "full"},
            missing_bundle="gmail_read_draft",
        )
        msg = resp.json()
        payload = msg.get("payload") or {}
        hdrs = _extract_gmail_headers(payload)
        body, attachments = _extract_gmail_body_and_attachments(payload)
        if len(body) > max_chars:
            body = body[:max_chars] + f"\n... (truncated at {max_chars} chars)"

        lines = [
            format_account_header(resolved),
            f"Message ID: {msg.get('id', message_id)}",
            f"Thread ID: {msg.get('threadId', '')}",
            f"From: {hdrs.get('from', '')}",
            f"To: {hdrs.get('to', '')}",
        ]
        if hdrs.get("cc"):
            lines.append(f"CC: {hdrs['cc']}")
        lines.append(f"Date: {hdrs.get('date', '')}")
        lines.append(f"Subject: {hdrs.get('subject', '(no subject)')}")
        if msg.get("labelIds"):
            lines.append(f"Labels: {', '.join(msg['labelIds'])}")
        if attachments:
            att_text = ", ".join(
                f"{a['filename']} ({format_byte_size(int(a.get('size') or 0))})"
                for a in attachments
            )
            lines.append(f"Attachments: {att_text}")
        lines.append("")
        lines.append(body or str(msg.get("snippet") or "(empty body)"))
        return "\n".join(lines), {
            "account": resolved.summary.account_id,
            "id": msg.get("id", message_id),
            "thread_id": msg.get("threadId", ""),
            "attachments": attachments,
        }

    async def _gmail_get_thread(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_GMAIL_READ, missing_bundle="gmail_read_draft"
        )
        thread_id_seg = _q(args.get("thread_id"), field_name="thread_id")
        thread_id = str(args["thread_id"]).strip()
        max_chars = max(500, min(int(args.get("max_body_chars") or 20000), 100000))

        resp = await self._api_call(
            resolved,
            method="GET",
            url=f"{GMAIL_API_BASE}/threads/{thread_id_seg}",
            params={"format": "full"},
            missing_bundle="gmail_read_draft",
        )
        thread = resp.json()
        messages = thread.get("messages") or []
        lines = [
            format_account_header(resolved),
            f"Thread ID: {thread.get('id', thread_id)} ({len(messages)} message(s))",
        ]
        remaining = max_chars
        for idx, msg in enumerate(messages, start=1):
            payload = msg.get("payload") or {}
            hdrs = _extract_gmail_headers(payload)
            body, _atts = _extract_gmail_body_and_attachments(payload)
            excerpt = body[:remaining] if remaining > 0 else "(truncated)"
            remaining = max(0, remaining - len(excerpt))
            lines.append(
                f"\n--- Message {idx} [{msg.get('id', '')}] ---\n"
                f"From: {hdrs.get('from', '')} | Date: {hdrs.get('date', '')}\n"
                f"Subject: {hdrs.get('subject', '(no subject)')}\n"
                f"{excerpt or msg.get('snippet', '')}"
            )
        return "\n".join(lines), {
            "account": resolved.summary.account_id,
            "thread_id": thread.get("id", thread_id),
            "message_count": len(messages),
        }

    async def _gmail_list_labels(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_GMAIL_READ, missing_bundle="gmail_read_draft"
        )
        resp = await self._api_call(
            resolved,
            method="GET",
            url=f"{GMAIL_API_BASE}/labels",
            missing_bundle="gmail_read_draft",
        )
        labels = resp.json().get("labels") or []
        lines = [format_account_header(resolved), f"Gmail labels ({len(labels)}):"]
        for lbl in labels:
            lines.append(
                f"- {lbl.get('name', '')} (id={lbl.get('id', '')}, type={lbl.get('type', '')})"
            )
        return "\n".join(lines), {"account": resolved.summary.account_id, "labels": labels}

    async def _gmail_create_draft(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_GMAIL_DRAFT, missing_bundle="gmail_read_draft"
        )
        to = validate_recipients(args.get("to"), field_name="to")
        if not to:
            raise PluginApiError("At least one `to` recipient is required.", code="invalid_args")
        raw_subject = args.get("subject")
        subject = validate_header_value(
            raw_subject if raw_subject is not None else "", field_name="subject"
        )
        body = str(args.get("body") or "")
        cc = validate_recipients(args.get("cc"), field_name="cc")
        bcc = validate_recipients(args.get("bcc"), field_name="bcc")
        reply_to_message_id: str | None = None
        if args.get("reply_to_message_id") is not None:
            reply_to_message_id = (
                validate_header_value(args["reply_to_message_id"], field_name="reply_to_message_id")
                or None
            )
        thread_id: str | None = None
        if args.get("thread_id") is not None:
            thread_id = validate_header_value(args["thread_id"], field_name="thread_id") or None
        attachments = resolve_attachment_files(
            args.get("attachments"),
            cwd=ctx.cwd,
            confinement_root=ctx.confinement_root,
        )
        raw = _build_mime_raw(
            to=to,
            subject=subject,
            body=body,
            cc=cc,
            bcc=bcc,
            html=bool(args.get("html")),
            reply_to_message_id=reply_to_message_id,
            attachments=attachments,
        )
        msg_obj: dict[str, Any] = {"raw": raw}
        if thread_id:
            msg_obj["threadId"] = thread_id

        resp = await self._api_call(
            resolved,
            method="POST",
            url=f"{GMAIL_API_BASE}/drafts",
            json_body={"message": msg_obj},
            missing_bundle="gmail_read_draft",
        )
        draft = resp.json()
        draft_id = draft.get("id", "")
        return (
            f"{format_account_header(resolved)}\nCreated Gmail draft {draft_id} "
            f"(To: {', '.join(to)} | Subject: {subject or '(no subject)'}).",
            {"account": resolved.summary.account_id, "draft_id": draft_id, "draft": draft},
        )

    async def _gmail_modify_labels(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_GMAIL_MODIFY, missing_bundle="gmail_send"
        )
        message_id_seg = _q(args.get("message_id"), field_name="message_id")
        message_id = str(args["message_id"]).strip()
        add_ids = normalize_string_list(args.get("add_label_ids"), field_name="add_label_ids")
        remove_ids = normalize_string_list(
            args.get("remove_label_ids"), field_name="remove_label_ids"
        )
        if not add_ids and not remove_ids:
            raise PluginApiError(
                "Provide at least one of `add_label_ids` or `remove_label_ids`.",
                code="invalid_args",
            )
        resp = await self._api_call(
            resolved,
            method="POST",
            url=f"{GMAIL_API_BASE}/messages/{message_id_seg}/modify",
            json_body={"addLabelIds": add_ids, "removeLabelIds": remove_ids},
            missing_bundle="gmail_send",
        )
        updated = resp.json()
        return (
            f"{format_account_header(resolved)}\nUpdated labels on Gmail message {message_id}. "
            f"Current labels: {', '.join(updated.get('labelIds') or [])}.",
            {"account": resolved.summary.account_id, "message": updated},
        )

    async def _gmail_send_message(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args,
            acceptable_scopes=_SCOPES_GMAIL_SEND,
            missing_bundle="gmail_send",
            require_explicit_when_multiple=True,
        )
        to = validate_recipients(args.get("to"), field_name="to")
        if not to:
            raise PluginApiError("At least one `to` recipient is required.", code="invalid_args")
        raw_subject = args.get("subject")
        subject = validate_header_value(
            raw_subject if raw_subject is not None else "", field_name="subject"
        )
        body = str(args.get("body") or "")
        cc = validate_recipients(args.get("cc"), field_name="cc")
        bcc = validate_recipients(args.get("bcc"), field_name="bcc")
        reply_to_message_id: str | None = None
        if args.get("reply_to_message_id") is not None:
            reply_to_message_id = (
                validate_header_value(args["reply_to_message_id"], field_name="reply_to_message_id")
                or None
            )
        thread_id: str | None = None
        if args.get("thread_id") is not None:
            thread_id = validate_header_value(args["thread_id"], field_name="thread_id") or None
        raw_atts = normalize_string_list(args.get("attachments"), field_name="attachments")

        approval_text = describe_email_approval(
            action="Send Gmail message",
            from_account=resolved.summary.display_tag,
            to=to,
            cc=cc,
            bcc=bcc,
            subject=subject,
            attachments=raw_atts,
            body=body,
        )
        refusal = await enforce_send_safety_policy(
            GOOGLE_WORKSPACE_PLUGIN_ID,
            tool_name="gmail_send_message",
            approval_text=approval_text,
            context=ctx,
            config_root=self._config_root,
        )
        if refusal is not None:
            raise PluginApiError(refusal, code="send_refused")

        attachments = resolve_attachment_files(
            raw_atts,
            cwd=ctx.cwd,
            confinement_root=ctx.confinement_root,
        )
        raw = _build_mime_raw(
            to=to,
            subject=subject,
            body=body,
            cc=cc,
            bcc=bcc,
            html=bool(args.get("html")),
            reply_to_message_id=reply_to_message_id,
            attachments=attachments,
        )
        payload: dict[str, Any] = {"raw": raw}
        if thread_id:
            payload["threadId"] = thread_id

        resp = await self._api_call(
            resolved,
            method="POST",
            url=f"{GMAIL_API_BASE}/messages/send",
            json_body=payload,
            missing_bundle="gmail_send",
        )
        sent = resp.json()
        return (
            f"{format_account_header(resolved)}\nSent Gmail message {sent.get('id', '')} "
            f"(thread {sent.get('threadId', '')}) to {', '.join(to)}.",
            {"account": resolved.summary.account_id, "message": sent},
        )

    async def _gmail_send_draft(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args,
            acceptable_scopes=_SCOPES_GMAIL_SEND,
            missing_bundle="gmail_send",
            require_explicit_when_multiple=True,
        )
        draft_id = validate_header_value(args.get("draft_id"), field_name="draft_id")
        if not draft_id:
            raise PluginApiError("`draft_id` is required.", code="invalid_args")

        approval_text = describe_email_approval(
            action="Send existing Gmail draft",
            from_account=resolved.summary.display_tag,
            extra_lines=(f"Draft ID: {draft_id}",),
        )
        refusal = await enforce_send_safety_policy(
            GOOGLE_WORKSPACE_PLUGIN_ID,
            tool_name="gmail_send_draft",
            approval_text=approval_text,
            context=ctx,
            config_root=self._config_root,
        )
        if refusal is not None:
            raise PluginApiError(refusal, code="send_refused")

        resp = await self._api_call(
            resolved,
            method="POST",
            url=f"{GMAIL_API_BASE}/drafts/send",
            json_body={"id": draft_id},
            missing_bundle="gmail_send",
        )
        sent = resp.json()
        return (
            f"{format_account_header(resolved)}\nSent Gmail draft {draft_id} "
            f"(message {sent.get('id', '')}).",
            {"account": resolved.summary.account_id, "message": sent},
        )

    # ------------------------------------------------------------------
    # Google Calendar
    # ------------------------------------------------------------------

    async def _calendar_list_calendars(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_CALENDAR_READ, missing_bundle="calendar"
        )
        resp = await self._api_call(
            resolved,
            method="GET",
            url=f"{CALENDAR_API_BASE}/users/me/calendarList",
            missing_bundle="calendar",
        )
        items = resp.json().get("items") or []
        lines = [format_account_header(resolved), f"Google Calendars ({len(items)}):"]
        for cal in items:
            primary = " [primary]" if cal.get("primary") else ""
            lines.append(
                f"- {cal.get('summary', '')}{primary} (id={cal.get('id', '')}, "
                f"role={cal.get('accessRole', '')}, tz={cal.get('timeZone', '')})"
            )
        return "\n".join(lines), {"account": resolved.summary.account_id, "calendars": items}

    async def _calendar_list_events(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_CALENDAR_READ, missing_bundle="calendar"
        )
        calendar_id, calendar_seg = _validate_calendar_id(args.get("calendar_id"))
        max_results = max(1, min(int(args.get("max_results") or 25), 100))
        params: dict[str, Any] = {"maxResults": max_results}
        single_events = args.get("single_events", True)
        if single_events:
            params["singleEvents"] = "true"
            params["orderBy"] = "startTime"
        if args.get("time_min"):
            params["timeMin"] = str(args["time_min"]).strip()
        if args.get("time_max"):
            params["timeMax"] = str(args["time_max"]).strip()
        if args.get("query"):
            params["q"] = str(args["query"]).strip()

        resp = await self._api_call(
            resolved,
            method="GET",
            url=f"{CALENDAR_API_BASE}/calendars/{calendar_seg}/events",
            params=params,
            missing_bundle="calendar",
        )
        items = resp.json().get("items") or []
        header = format_account_header(resolved)
        if not items:
            return (
                f"{header}\nNo events found in calendar {calendar_id!r}.",
                {"account": resolved.summary.account_id, "events": []},
            )

        lines = [header, f"Events in {calendar_id!r} ({len(items)}):"]
        for ev in items:
            start = (ev.get("start") or {}).get("dateTime") or (ev.get("start") or {}).get(
                "date", ""
            )
            end = (ev.get("end") or {}).get("dateTime") or (ev.get("end") or {}).get("date", "")
            attendees = [a.get("email", "") for a in (ev.get("attendees") or []) if a.get("email")]
            att_note = f" | Attendees: {', '.join(attendees)}" if attendees else ""
            ev_id = ev.get("id", "")
            ev_summary = ev.get("summary", "(no title)")
            lines.append(f"- [{ev_id}] {ev_summary} | {start} -> {end}{att_note}")
        return "\n".join(lines), {"account": resolved.summary.account_id, "events": items}

    async def _calendar_get_event(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_CALENDAR_READ, missing_bundle="calendar"
        )
        _calendar_id, calendar_seg = _validate_calendar_id(args.get("calendar_id"))
        event_seg = _q(args.get("event_id"), field_name="event_id")
        event_id = str(args["event_id"]).strip()

        resp = await self._api_call(
            resolved,
            method="GET",
            url=f"{CALENDAR_API_BASE}/calendars/{calendar_seg}/events/{event_seg}",
            missing_bundle="calendar",
        )
        ev = resp.json()
        start = (ev.get("start") or {}).get("dateTime") or (ev.get("start") or {}).get("date", "")
        end = (ev.get("end") or {}).get("dateTime") or (ev.get("end") or {}).get("date", "")
        attendees = [
            f"{a.get('email', '')} ({a.get('responseStatus', 'unknown')})"
            for a in (ev.get("attendees") or [])
        ]
        lines = [
            format_account_header(resolved),
            f"Event ID: {ev.get('id', event_id)}",
            f"Summary: {ev.get('summary', '(no title)')}",
            f"When: {start} -> {end}",
        ]
        if ev.get("location"):
            lines.append(f"Location: {ev['location']}")
        if attendees:
            lines.append(f"Attendees: {', '.join(attendees)}")
        if ev.get("description"):
            lines.append(f"Description:\n{ev['description']}")
        return "\n".join(lines), {"account": resolved.summary.account_id, "event": ev}

    async def _calendar_create_event(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        has_external = _has_attendees(args)
        resolved = self._resolve_and_check_scope(
            args,
            acceptable_scopes=_SCOPES_CALENDAR_WRITE,
            missing_bundle="calendar",
            require_explicit_when_multiple=has_external,
        )
        summary = str(args.get("summary") or "").strip()
        start = str(args.get("start") or "").strip()
        end = str(args.get("end") or "").strip()
        if not summary or not start or not end:
            raise PluginApiError("`summary`, `start`, and `end` are required.", code="invalid_args")

        _calendar_id, calendar_seg = _validate_calendar_id(args.get("calendar_id"))
        all_day = bool(args.get("all_day"))
        tz = str(args["timezone"]).strip() if args.get("timezone") else None
        attendees = validate_recipients(args.get("attendees"), field_name="attendees")

        if attendees:
            approval_text = self._describe_calendar_write(
                "Create Google Calendar event", args, ctx.cwd
            )
            refusal = await enforce_send_safety_policy(
                GOOGLE_WORKSPACE_PLUGIN_ID,
                tool_name="calendar_create_event",
                approval_text=approval_text,
                context=ctx,
                config_root=self._config_root,
            )
            if refusal is not None:
                raise PluginApiError(refusal, code="send_refused")

        body: dict[str, Any] = {
            "summary": summary,
            "start": _format_calendar_time(start, all_day=all_day, timezone_name=tz),
            "end": _format_calendar_time(end, all_day=all_day, timezone_name=tz),
        }
        if args.get("description"):
            body["description"] = str(args["description"])
        if args.get("location"):
            body["location"] = str(args["location"])
        if attendees:
            body["attendees"] = [{"email": email} for email in attendees]

        params: dict[str, Any] = {}
        if args.get("send_updates") is not None:
            params["sendUpdates"] = str(args["send_updates"])
        elif attendees:
            params["sendUpdates"] = "all"

        resp = await self._api_call(
            resolved,
            method="POST",
            url=f"{CALENDAR_API_BASE}/calendars/{calendar_seg}/events",
            params=params or None,
            json_body=body,
            missing_bundle="calendar",
        )
        created = resp.json()
        return (
            f"{format_account_header(resolved)}\nCreated calendar event {created.get('id', '')}: "
            f"{created.get('summary', summary)} ({start} -> {end}).",
            {"account": resolved.summary.account_id, "event": created},
        )

    async def _calendar_update_event(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        has_external = _has_attendees(args)
        resolved = self._resolve_and_check_scope(
            args,
            acceptable_scopes=_SCOPES_CALENDAR_WRITE,
            missing_bundle="calendar",
            require_explicit_when_multiple=has_external,
        )
        _calendar_id, calendar_seg = _validate_calendar_id(args.get("calendar_id"))
        event_seg = _q(args.get("event_id"), field_name="event_id")
        event_id = str(args["event_id"]).strip()

        attendees = (
            validate_recipients(args.get("attendees"), field_name="attendees")
            if "attendees" in args
            else []
        )
        if attendees:
            approval_text = self._describe_calendar_write(
                "Update Google Calendar event", args, ctx.cwd
            )
            refusal = await enforce_send_safety_policy(
                GOOGLE_WORKSPACE_PLUGIN_ID,
                tool_name="calendar_update_event",
                approval_text=approval_text,
                context=ctx,
                config_root=self._config_root,
            )
            if refusal is not None:
                raise PluginApiError(refusal, code="send_refused")

        all_day = bool(args.get("all_day"))
        tz = str(args["timezone"]).strip() if args.get("timezone") else None
        patch: dict[str, Any] = {}
        if args.get("summary") is not None:
            patch["summary"] = str(args["summary"])
        if args.get("description") is not None:
            patch["description"] = str(args["description"])
        if args.get("location") is not None:
            patch["location"] = str(args["location"])
        if args.get("start"):
            patch["start"] = _format_calendar_time(
                str(args["start"]), all_day=all_day, timezone_name=tz
            )
        if args.get("end"):
            patch["end"] = _format_calendar_time(
                str(args["end"]), all_day=all_day, timezone_name=tz
            )
        if "attendees" in args and args.get("attendees") is not None:
            patch["attendees"] = [{"email": email} for email in attendees]
        if not patch:
            raise PluginApiError("Provide at least one field to update.", code="invalid_args")

        params: dict[str, Any] = {}
        if args.get("send_updates") is not None:
            params["sendUpdates"] = str(args["send_updates"])
        elif attendees:
            params["sendUpdates"] = "all"

        resp = await self._api_call(
            resolved,
            method="PATCH",
            url=f"{CALENDAR_API_BASE}/calendars/{calendar_seg}/events/{event_seg}",
            params=params or None,
            json_body=patch,
            missing_bundle="calendar",
        )
        updated = resp.json()
        updated_id = updated.get("id", event_id)
        return (
            f"{format_account_header(resolved)}\nUpdated calendar event {updated_id}: "
            f"{updated.get('summary', '')}.",
            {"account": resolved.summary.account_id, "event": updated},
        )

    async def _calendar_delete_event(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args,
            acceptable_scopes=_SCOPES_CALENDAR_WRITE,
            missing_bundle="calendar",
            require_explicit_when_multiple=True,
        )
        calendar_id, calendar_seg = _validate_calendar_id(args.get("calendar_id"))
        event_seg = _q(args.get("event_id"), field_name="event_id")
        event_id = str(args["event_id"]).strip()

        approval_text = (
            f"Delete Google Calendar event\n"
            f"Account: {sanitize_approval_line(resolved.summary.display_tag)}\n"
            f"Calendar: {sanitize_approval_line(calendar_id)}\n"
            f"Event ID: {sanitize_approval_line(event_id)}"
        )
        refusal = await enforce_send_safety_policy(
            GOOGLE_WORKSPACE_PLUGIN_ID,
            tool_name="calendar_delete_event",
            approval_text=approval_text,
            context=ctx,
            config_root=self._config_root,
        )
        if refusal is not None:
            raise PluginApiError(refusal, code="send_refused")

        params = {"sendUpdates": str(args.get("send_updates") or "none")}
        await self._api_call(
            resolved,
            method="DELETE",
            url=f"{CALENDAR_API_BASE}/calendars/{calendar_seg}/events/{event_seg}",
            params=params,
            missing_bundle="calendar",
        )
        return (
            f"{format_account_header(resolved)}\nDeleted event {event_id} "
            f"from calendar {calendar_id!r}.",
            {"account": resolved.summary.account_id, "deleted": True, "event_id": event_id},
        )

    # ------------------------------------------------------------------
    # Google Drive
    # ------------------------------------------------------------------

    async def _drive_search(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_DRIVE_READ, missing_bundle="drive"
        )
        clauses: list[str] = []
        if not args.get("include_trashed"):
            clauses.append("trashed = false")
        if args.get("name"):
            escaped = _escape_drive_q_literal(str(args["name"]).strip())
            clauses.append(f"name contains '{escaped}'")
        if args.get("mime_type"):
            escaped = _escape_drive_q_literal(str(args["mime_type"]).strip())
            clauses.append(f"mimeType = '{escaped}'")
        if args.get("folder_id"):
            escaped = _escape_drive_q_literal(str(args["folder_id"]).strip())
            clauses.append(f"'{escaped}' in parents")
        if args.get("shared_with_me"):
            clauses.append("sharedWithMe = true")
        if args.get("query"):
            raw_q = str(args["query"]).strip()
            # Only pass through raw Drive filter syntax when explicitly requested
            # or when a concrete Drive field/operator predicate is detected; wrap
            # natural-language phrases (including words like "and"/"or") safely.
            if args.get("raw_query") or _DRIVE_RAW_QUERY_RE.search(raw_q):
                clauses.append(f"({raw_q})")
            else:
                escaped = _escape_drive_q_literal(raw_q)
                clauses.append(f"(name contains '{escaped}' or fullText contains '{escaped}')")

        max_results = max(1, min(int(args.get("max_results") or 25), 100))
        params: dict[str, Any] = {
            "pageSize": max_results,
            "fields": "files(id,name,mimeType,size,modifiedTime,webViewLink,parents)",
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        if clauses:
            params["q"] = " and ".join(clauses)
        resp = await self._api_call(
            resolved,
            method="GET",
            url=f"{DRIVE_API_BASE}/files",
            params=params,
            missing_bundle="drive",
        )
        files = resp.json().get("files") or []
        header = format_account_header(resolved)
        if not files:
            return (
                f"{header}\nNo Google Drive files matched.",
                {"account": resolved.summary.account_id, "files": []},
            )

        lines = [header, f"Found {len(files)} Drive file(s):"]
        for item in files:
            size_str = (
                format_byte_size(int(item["size"])) if item.get("size") is not None else "n/a"
            )
            lines.append(
                f"- [{item.get('id', '')}] {item.get('name', '')} | {item.get('mimeType', '')} | "
                f"size={size_str} | modified={item.get('modifiedTime', '')}"
            )
        return "\n".join(lines), {"account": resolved.summary.account_id, "files": files}

    async def _drive_list_folder(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        folder_id = str(args.get("folder_id") or "root").strip()
        delegated = {
            "folder_id": folder_id,
            "max_results": args.get("max_results") or 50,
            "account": args.get("account"),
        }
        return await self._drive_search(delegated, _ctx)

    async def _drive_get_file(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_DRIVE_READ, missing_bundle="drive"
        )
        file_seg = _q(args.get("file_id"), field_name="file_id")
        file_id = str(args["file_id"]).strip()

        resp = await self._api_call(
            resolved,
            method="GET",
            url=f"{DRIVE_API_BASE}/files/{file_seg}",
            params={
                "fields": (
                    "id,name,mimeType,size,modifiedTime,createdTime,"
                    "webViewLink,owners,parents,shared"
                ),
                "supportsAllDrives": "true",
            },
            missing_bundle="drive",
        )
        meta = resp.json()
        size_str = format_byte_size(int(meta["size"])) if meta.get("size") is not None else "n/a"
        lines = [
            format_account_header(resolved),
            f"File ID: {meta.get('id', file_id)}",
            f"Name: {meta.get('name', '')}",
            f"MIME Type: {meta.get('mimeType', '')}",
            f"Size: {size_str}",
            f"Modified: {meta.get('modifiedTime', '')}",
        ]
        if meta.get("webViewLink"):
            lines.append(f"Link: {meta['webViewLink']}")
        return "\n".join(lines), {"account": resolved.summary.account_id, "file": meta}

    async def _drive_read_file(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_DRIVE_READ, missing_bundle="drive"
        )
        file_seg = _q(args.get("file_id"), field_name="file_id")
        file_id = str(args["file_id"]).strip()
        max_bytes = max(1024, min(int(args.get("max_bytes") or 200_000), DRIVE_READ_HARD_MAX_BYTES))

        meta_resp = await self._api_call(
            resolved,
            method="GET",
            url=f"{DRIVE_API_BASE}/files/{file_seg}",
            params={"fields": "id,name,mimeType,size", "supportsAllDrives": "true"},
            missing_bundle="drive",
        )
        meta = meta_resp.json()
        name = str(meta.get("name") or file_id)
        mime_type = str(meta.get("mimeType") or "")

        if mime_type in _GOOGLE_EXPORT_MIMES or mime_type.startswith(
            "application/vnd.google-apps."
        ):
            raw_export_mime = args.get("export_mime_type")
            export_mime = validate_mime_type(
                str(raw_export_mime)
                if raw_export_mime is not None
                else (_GOOGLE_EXPORT_MIMES.get(mime_type) or "text/plain")
            )
            dl_resp = await self._api_call(
                resolved,
                method="GET",
                url=f"{DRIVE_API_BASE}/files/{file_seg}/export",
                params={"mimeType": export_mime},
                headers={"Accept": "*/*"},
                missing_bundle="drive",
            )
            raw_bytes = dl_resp.content
            exported = True
        else:
            raw_size = meta.get("size")
            if raw_size is not None and int(raw_size) > max_bytes:
                raise PluginApiError(
                    f"Drive file {name!r} is {format_byte_size(int(raw_size))}, exceeding "
                    f"max_bytes={format_byte_size(max_bytes)}. Increase max_bytes (up to 5 MiB) "
                    "or inspect metadata with drive_get_file.",
                    code="file_too_large",
                )
            dl_resp = await self._api_call(
                resolved,
                method="GET",
                url=f"{DRIVE_API_BASE}/files/{file_seg}",
                params={"alt": "media", "supportsAllDrives": "true"},
                headers={"Accept": "*/*"},
                missing_bundle="drive",
            )
            raw_bytes = dl_resp.content
            exported = False

        truncated = False
        if len(raw_bytes) > max_bytes:
            raw_bytes = raw_bytes[:max_bytes]
            truncated = True

        if b"\x00" in raw_bytes[:4096]:
            return (
                f"{format_account_header(resolved)}\nFile {name!r} ({mime_type}, "
                f"{format_byte_size(len(raw_bytes))}) appears to be binary and cannot be "
                "rendered as plain text.",
                {"account": resolved.summary.account_id, "file": meta, "binary": True},
            )

        text = raw_bytes.decode("utf-8", errors="replace")
        suffix = f"\n... (truncated at {max_bytes} bytes)" if truncated else ""
        return (
            f"{format_account_header(resolved)}\nFile: {name} ({mime_type})\n\n{text}{suffix}",
            {
                "account": resolved.summary.account_id,
                "file": meta,
                "exported": exported,
                "truncated": truncated,
            },
        )

    async def _drive_create_folder(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_DRIVE_WRITE, missing_bundle="drive"
        )
        name = str(args.get("name") or "").strip()
        if not name:
            raise PluginApiError("Folder `name` is required.", code="invalid_args")
        body: dict[str, Any] = {
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
        }
        if args.get("parent_id"):
            body["parents"] = [str(args["parent_id"]).strip()]

        resp = await self._api_call(
            resolved,
            method="POST",
            url=f"{DRIVE_API_BASE}/files",
            params={"supportsAllDrives": "true", "fields": "id,name,mimeType,webViewLink,parents"},
            json_body=body,
            missing_bundle="drive",
        )
        folder = resp.json()
        return (
            f"{format_account_header(resolved)}\nCreated Google Drive folder "
            f"{folder.get('name', name)!r} (id={folder.get('id', '')}).",
            {"account": resolved.summary.account_id, "folder": folder},
        )

    async def _drive_upload_file(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_DRIVE_WRITE, missing_bundle="drive"
        )
        source = resolve_upload_source(
            file_path=args.get("file_path") if isinstance(args.get("file_path"), str) else None,
            content=args.get("content") if isinstance(args.get("content"), str) else None,
            name=args.get("name") if isinstance(args.get("name"), str) else None,
            mime_type=args.get("mime_type") if isinstance(args.get("mime_type"), str) else None,
            cwd=ctx.cwd,
            confinement_root=ctx.confinement_root,
            max_bytes=MAX_UPLOAD_BYTES,
        )

        metadata: dict[str, Any] = {"name": source.filename, "mimeType": source.mime_type}
        if args.get("parent_id"):
            metadata["parents"] = [str(args["parent_id"]).strip()]

        if source.size <= self._resumable_threshold_bytes:
            boundary = f"lop_{secrets.token_hex(12)}"
            meta_bytes = json.dumps(metadata).encode("utf-8")
            body_bytes = (
                (
                    f"--{boundary}\r\n" "Content-Type: application/json; charset=UTF-8\r\n\r\n"
                ).encode("utf-8")
                + meta_bytes
                + (f"\r\n--{boundary}\r\n" f"Content-Type: {source.mime_type}\r\n\r\n").encode(
                    "utf-8"
                )
                + source.read_all()
                + f"\r\n--{boundary}--\r\n".encode("utf-8")
            )

            resp = await self._api_call(
                resolved,
                method="POST",
                url=f"{DRIVE_UPLOAD_BASE}/files",
                params={
                    "uploadType": "multipart",
                    "supportsAllDrives": "true",
                    "fields": "id,name,mimeType,size,webViewLink",
                },
                content=body_bytes,
                headers={"Content-Type": f"multipart/related; boundary={boundary}"},
                missing_bundle="drive",
                timeout_s=UPLOAD_HTTP_TIMEOUT_S,
            )
            uploaded = resp.json()
            mode = "multipart"
        else:
            # Resumable chunked upload (>5 MiB up to 100 MiB)
            init_resp = await self._api_call(
                resolved,
                method="POST",
                url=f"{DRIVE_UPLOAD_BASE}/files",
                params={
                    "uploadType": "resumable",
                    "supportsAllDrives": "true",
                    "fields": "id,name,mimeType,size,webViewLink",
                },
                json_body=metadata,
                headers={
                    "X-Upload-Content-Type": source.mime_type,
                    "X-Upload-Content-Length": str(source.size),
                },
                missing_bundle="drive",
                timeout_s=UPLOAD_HTTP_TIMEOUT_S,
            )
            raw_upload_uri = init_resp.headers.get("Location") or init_resp.headers.get("location")
            if not raw_upload_uri:
                raise PluginApiError(
                    "Google Drive resumable upload did not return a session Location URI.",
                    code="upload_failed",
                )
            upload_uri = _validate_drive_upload_uri(raw_upload_uri)

            uploaded: dict[str, Any] = {}
            completed = False
            chunk_size = max(256 * 1024, self._resumable_chunk_bytes)
            for start, end, chunk in source.iter_chunks(chunk_size):
                chunk_resp = await self._api_call(
                    resolved,
                    method="PUT",
                    url=upload_uri,
                    content=chunk,
                    headers={
                        "Content-Type": source.mime_type,
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {start}-{end}/{source.size}",
                    },
                    missing_bundle="drive",
                    timeout_s=UPLOAD_HTTP_TIMEOUT_S,
                )
                if chunk_resp.status_code in (200, 201):
                    try:
                        body_json = chunk_resp.json()
                    except ValueError as exc:
                        raise PluginApiError(
                            "Google Drive resumable upload returned invalid JSON upon completion.",
                            code="upload_failed",
                            status_code=chunk_resp.status_code,
                        ) from exc
                    if (
                        not isinstance(body_json, dict)
                        or not str(body_json.get("id") or "").strip()
                    ):
                        raise PluginApiError(
                            "Google Drive resumable upload completed without a Drive file ID.",
                            code="upload_failed",
                            status_code=chunk_resp.status_code,
                        )
                    uploaded = body_json
                    completed = True
                    break
                if chunk_resp.status_code != 308:
                    raise PluginApiError(
                        f"Google Drive resumable chunk upload returned unexpected HTTP "
                        f"{chunk_resp.status_code}.",
                        code="upload_failed",
                        status_code=chunk_resp.status_code,
                    )
            if not completed:
                raise PluginApiError(
                    "Google Drive resumable upload did not finalize after sending all chunks.",
                    code="upload_failed",
                )
            mode = "resumable"

        return (
            f"{format_account_header(resolved)}\nUploaded {source.filename!r} "
            f"({format_byte_size(source.size)}, {mode}) to Google Drive "
            f"(id={uploaded.get('id', '')}).",
            {
                "account": resolved.summary.account_id,
                "upload_mode": mode,
                "size": source.size,
                "file": uploaded,
            },
        )

    async def _drive_share_file(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args,
            acceptable_scopes=_SCOPES_DRIVE_WRITE,
            missing_bundle="drive",
            require_explicit_when_multiple=True,
        )
        file_seg = _q(args.get("file_id"), field_name="file_id")
        file_id = str(args["file_id"]).strip()
        role = str(args.get("role") or "reader").strip()
        share_type = str(args.get("share_type") or "user").strip()
        email_address = str(args.get("email_address") or "").strip()
        domain = str(args.get("domain") or "").strip()

        if share_type in ("user", "group") and not email_address:
            raise PluginApiError(
                f"`email_address` is required when share_type={share_type!r}.",
                code="invalid_args",
            )
        if share_type == "domain" and not domain:
            raise PluginApiError(
                "`domain` is required when share_type='domain'.", code="invalid_args"
            )

        target_desc = email_address or domain or "anyone with the link"
        approval_text = (
            f"Share Google Drive file\n"
            f"Account: {sanitize_approval_line(resolved.summary.display_tag)}\n"
            f"File ID: {sanitize_approval_line(file_id)}\n"
            f"Role: {sanitize_approval_line(role)}\n"
            f"Target: {sanitize_approval_line(share_type)} ({sanitize_approval_line(target_desc)})"
        )
        if args.get("message"):
            approval_text += f"\nMessage: {truncate_preview(str(args['message']))}"

        refusal = await enforce_send_safety_policy(
            GOOGLE_WORKSPACE_PLUGIN_ID,
            tool_name="drive_share_file",
            approval_text=approval_text,
            context=ctx,
            config_root=self._config_root,
        )
        if refusal is not None:
            raise PluginApiError(refusal, code="send_refused")

        body: dict[str, Any] = {"role": role, "type": share_type}
        if email_address:
            body["emailAddress"] = email_address
        if domain:
            body["domain"] = domain
        params: dict[str, Any] = {"supportsAllDrives": "true"}
        if share_type in ("user", "group"):
            send_email = bool(args.get("send_notification_email", True))
            params["sendNotificationEmail"] = "true" if send_email else "false"
            if send_email and args.get("message"):
                params["emailMessage"] = str(args["message"])

        resp = await self._api_call(
            resolved,
            method="POST",
            url=f"{DRIVE_API_BASE}/files/{file_seg}/permissions",
            params=params,
            json_body=body,
            missing_bundle="drive",
        )
        perm = resp.json()
        return (
            f"{format_account_header(resolved)}\nShared Google Drive file {file_id} as {role} "
            f"with {share_type}:{target_desc} (permission id={perm.get('id', '')}).",
            {"account": resolved.summary.account_id, "permission": perm},
        )

    # ------------------------------------------------------------------
    # Approval description helpers
    # ------------------------------------------------------------------

    def _describe_calendar_write(self, action: str, args: dict[str, Any], _cwd: str) -> str:
        acct = self._account_tag(args)
        attendees = normalize_recipients(args.get("attendees"))
        lines = [
            sanitize_approval_line(action),
            f"Account: {sanitize_approval_line(acct)}",
            f"Calendar: {sanitize_approval_line(args.get('calendar_id') or 'primary')}",
        ]
        if args.get("event_id"):
            lines.append(f"Event ID: {sanitize_approval_line(args['event_id'])}")
        if args.get("summary"):
            lines.append(f"Summary: {sanitize_approval_line(args['summary'])}")
        if args.get("start") or args.get("end"):
            lines.append(
                f"When: {sanitize_approval_line(args.get('start', '?'))} -> "
                f"{sanitize_approval_line(args.get('end', '?'))}"
            )
        if attendees:
            safe_attendees = ", ".join(sanitize_approval_line(a) for a in attendees)
            lines.append(f"Attendees ({len(attendees)}): {safe_attendees}")
        if args.get("location"):
            lines.append(f"Location: {sanitize_approval_line(args['location'])}")
        if args.get("description"):
            lines.append(f"Preview: {truncate_preview(str(args['description']))}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Tool specs & VirtualMcpServer interface
    # ------------------------------------------------------------------

    def _tool_specs(self) -> list[dict[str, Any]]:
        acct_prop: dict[str, Any] = {
            "type": "string",
            "description": (
                "Optional Google account selector (label, email, domain, or account_id). "
                "Required for send/share/delete when >=2 accounts are connected."
            ),
        }

        return [
            {
                "name": "list_accounts",
                "description": (
                    "List all connected Google Workspace accounts, labels, default flag, "
                    "granted scope bundles, and status."
                ),
                "parameters": {"type": "object", "properties": {}},
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._list_accounts,
            },
            # Gmail
            {
                "name": "gmail_search",
                "description": "Search Gmail messages using standard Gmail query syntax.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Gmail search query (e.g. 'from:alice newer_than:7d').",
                        },
                        "max_results": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 50,
                            "default": 10,
                        },
                        "label_ids": {"type": "array", "items": {"type": "string"}},
                        "include_spam_trash": {"type": "boolean", "default": False},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._gmail_search,
            },
            {
                "name": "gmail_get_message",
                "description": (
                    "Read a single Gmail message including headers, body text, "
                    "and attachment metadata."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["message_id"],
                    "properties": {
                        "message_id": {"type": "string"},
                        "max_body_chars": {"type": "integer", "default": 20000},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._gmail_get_message,
            },
            {
                "name": "gmail_get_thread",
                "description": "Read all messages in a Gmail thread in chronological order.",
                "parameters": {
                    "type": "object",
                    "required": ["thread_id"],
                    "properties": {
                        "thread_id": {"type": "string"},
                        "max_body_chars": {"type": "integer", "default": 20000},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._gmail_get_thread,
            },
            {
                "name": "gmail_list_labels",
                "description": "List all Gmail labels for a connected Google account.",
                "parameters": {"type": "object", "properties": {"account": acct_prop}},
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._gmail_list_labels,
            },
            {
                "name": "gmail_create_draft",
                "description": "Create a Gmail draft message without sending it.",
                "parameters": {
                    "type": "object",
                    "required": ["to", "subject", "body"],
                    "properties": {
                        "to": {
                            "oneOf": [
                                {"type": "string"},
                                {"type": "array", "items": {"type": "string"}},
                            ]
                        },
                        "subject": {"type": "string"},
                        "body": {"type": "string"},
                        "cc": {
                            "oneOf": [
                                {"type": "string"},
                                {"type": "array", "items": {"type": "string"}},
                            ]
                        },
                        "bcc": {
                            "oneOf": [
                                {"type": "string"},
                                {"type": "array", "items": {"type": "string"}},
                            ]
                        },
                        "html": {"type": "boolean", "default": False},
                        "reply_to_message_id": {"type": "string"},
                        "thread_id": {"type": "string"},
                        "attachments": {"type": "array", "items": {"type": "string"}},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "write",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": False},
                "describe_approval": lambda args, _cwd: describe_email_approval(
                    action="Create Gmail draft",
                    from_account=self._account_tag(args),
                    to=normalize_recipients(args.get("to")),
                    cc=normalize_recipients(args.get("cc")),
                    bcc=normalize_recipients(args.get("bcc")),
                    subject=str(args.get("subject") or ""),
                    attachments=args.get("attachments") or (),
                    body=str(args.get("body") or ""),
                ),
                "handler": self._gmail_create_draft,
            },
            {
                "name": "gmail_modify_labels",
                "description": (
                    "Add or remove labels on a Gmail message " "(e.g. archive, mark read, star)."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["message_id"],
                    "properties": {
                        "message_id": {"type": "string"},
                        "add_label_ids": {"type": "array", "items": {"type": "string"}},
                        "remove_label_ids": {"type": "array", "items": {"type": "string"}},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "write",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": False},
                "describe_approval": lambda args, _cwd: (
                    "Modify Gmail labels\n"
                    f"Account: {sanitize_approval_line(self._account_tag(args))}\n"
                    f"Message ID: {sanitize_approval_line(args.get('message_id', '?'))}\n"
                    f"Add: {_format_approval_list(args.get('add_label_ids'))} | "
                    f"Remove: {_format_approval_list(args.get('remove_label_ids'))}"
                ),
                "handler": self._gmail_modify_labels,
            },
            {
                "name": "gmail_send_message",
                "description": (
                    "Send an email immediately via Gmail. "
                    "Requires explicit `account` when >=2 accounts are connected."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["to", "subject", "body"],
                    "properties": {
                        "to": {
                            "oneOf": [
                                {"type": "string"},
                                {"type": "array", "items": {"type": "string"}},
                            ]
                        },
                        "subject": {"type": "string"},
                        "body": {"type": "string"},
                        "cc": {
                            "oneOf": [
                                {"type": "string"},
                                {"type": "array", "items": {"type": "string"}},
                            ]
                        },
                        "bcc": {
                            "oneOf": [
                                {"type": "string"},
                                {"type": "array", "items": {"type": "string"}},
                            ]
                        },
                        "html": {"type": "boolean", "default": False},
                        "reply_to_message_id": {"type": "string"},
                        "thread_id": {"type": "string"},
                        "attachments": {"type": "array", "items": {"type": "string"}},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "exec",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": True},
                "describe_approval": lambda args, _cwd: describe_email_approval(
                    action="Send Gmail message",
                    from_account=self._account_tag(args),
                    to=normalize_recipients(args.get("to")),
                    cc=normalize_recipients(args.get("cc")),
                    bcc=normalize_recipients(args.get("bcc")),
                    subject=str(args.get("subject") or ""),
                    attachments=args.get("attachments") or (),
                    body=str(args.get("body") or ""),
                ),
                "handler": self._gmail_send_message,
            },
            {
                "name": "gmail_send_draft",
                "description": (
                    "Send an existing Gmail draft by ID. "
                    "Requires explicit `account` when >=2 accounts are connected."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["draft_id"],
                    "properties": {
                        "draft_id": {"type": "string"},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "exec",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": True},
                "describe_approval": lambda args, _cwd: describe_email_approval(
                    action="Send Gmail draft",
                    from_account=self._account_tag(args),
                    extra_lines=(f"Draft ID: {args.get('draft_id', '?')}",),
                ),
                "handler": self._gmail_send_draft,
            },
            # Calendar
            {
                "name": "calendar_list_calendars",
                "description": "List Google Calendars accessible to a connected Google account.",
                "parameters": {"type": "object", "properties": {"account": acct_prop}},
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._calendar_list_calendars,
            },
            {
                "name": "calendar_list_events",
                "description": (
                    "List events from a Google Calendar within an optional " "time range or query."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "calendar_id": {"type": "string", "default": "primary"},
                        "time_min": {"type": "string", "description": "RFC 3339 lower bound."},
                        "time_max": {"type": "string", "description": "RFC 3339 upper bound."},
                        "query": {"type": "string"},
                        "max_results": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 100,
                            "default": 25,
                        },
                        "single_events": {"type": "boolean", "default": True},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._calendar_list_events,
            },
            {
                "name": "calendar_get_event",
                "description": "Get full details of one Google Calendar event.",
                "parameters": {
                    "type": "object",
                    "required": ["event_id"],
                    "properties": {
                        "event_id": {"type": "string"},
                        "calendar_id": {"type": "string", "default": "primary"},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._calendar_get_event,
            },
            {
                "name": "calendar_create_event",
                "description": (
                    "Create a Google Calendar event "
                    "(escalates to exec approval when external attendees are invited)."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["summary", "start", "end"],
                    "properties": {
                        "summary": {"type": "string"},
                        "start": {
                            "type": "string",
                            "description": "ISO 8601 datetime or YYYY-MM-DD for all-day.",
                        },
                        "end": {
                            "type": "string",
                            "description": "ISO 8601 datetime or YYYY-MM-DD for all-day.",
                        },
                        "calendar_id": {"type": "string", "default": "primary"},
                        "description": {"type": "string"},
                        "location": {"type": "string"},
                        "timezone": {"type": "string"},
                        "all_day": {"type": "boolean", "default": False},
                        "attendees": {"type": "array", "items": {"type": "string"}},
                        "send_updates": {
                            "type": "string",
                            "enum": ["all", "externalOnly", "none"],
                            "default": "all",
                        },
                        "account": acct_prop,
                    },
                },
                "approval_tier": "write",
                "call_approval_tier": _calendar_approval_tier,
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": False},
                "describe_approval": lambda args, cwd: self._describe_calendar_write(
                    "Create Google Calendar event", args, cwd
                ),
                "handler": self._calendar_create_event,
            },
            {
                "name": "calendar_update_event",
                "description": (
                    "Update an existing Google Calendar event "
                    "(escalates to exec approval when attendees are set)."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["event_id"],
                    "properties": {
                        "event_id": {"type": "string"},
                        "calendar_id": {"type": "string", "default": "primary"},
                        "summary": {"type": "string"},
                        "start": {"type": "string"},
                        "end": {"type": "string"},
                        "description": {"type": "string"},
                        "location": {"type": "string"},
                        "timezone": {"type": "string"},
                        "all_day": {"type": "boolean"},
                        "attendees": {"type": "array", "items": {"type": "string"}},
                        "send_updates": {
                            "type": "string",
                            "enum": ["all", "externalOnly", "none"],
                            "default": "all",
                        },
                        "account": acct_prop,
                    },
                },
                "approval_tier": "write",
                "call_approval_tier": _calendar_approval_tier,
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": False},
                "describe_approval": lambda args, cwd: self._describe_calendar_write(
                    "Update Google Calendar event", args, cwd
                ),
                "handler": self._calendar_update_event,
            },
            {
                "name": "calendar_delete_event",
                "description": (
                    "Delete a Google Calendar event. "
                    "Requires explicit `account` when >=2 accounts are connected."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["event_id"],
                    "properties": {
                        "event_id": {"type": "string"},
                        "calendar_id": {"type": "string", "default": "primary"},
                        "send_updates": {
                            "type": "string",
                            "enum": ["all", "externalOnly", "none"],
                            "default": "none",
                        },
                        "account": acct_prop,
                    },
                },
                "approval_tier": "exec",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": True},
                "describe_approval": lambda args, _cwd: (
                    f"Delete Google Calendar event\n"
                    f"Account: {sanitize_approval_line(self._account_tag(args))}\n"
                    f"Calendar: {sanitize_approval_line(args.get('calendar_id') or 'primary')}\n"
                    f"Event ID: {sanitize_approval_line(args.get('event_id', '?'))}"
                ),
                "handler": self._calendar_delete_event,
            },
            # Drive
            {
                "name": "drive_search",
                "description": (
                    "Search Google Drive files by query, filename, MIME type, "
                    "folder, or shared status."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "raw_query": {
                            "type": "boolean",
                            "default": False,
                            "description": "Treat `query` strictly as raw Drive API query syntax.",
                        },
                        "name": {"type": "string"},
                        "mime_type": {"type": "string"},
                        "folder_id": {"type": "string"},
                        "shared_with_me": {"type": "boolean", "default": False},
                        "include_trashed": {"type": "boolean", "default": False},
                        "max_results": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 100,
                            "default": 25,
                        },
                        "account": acct_prop,
                    },
                },
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._drive_search,
            },
            {
                "name": "drive_list_folder",
                "description": "List items inside a Google Drive folder (defaults to 'root').",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "folder_id": {"type": "string", "default": "root"},
                        "max_results": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 100,
                            "default": 50,
                        },
                        "account": acct_prop,
                    },
                },
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._drive_list_folder,
            },
            {
                "name": "drive_get_file",
                "description": "Get metadata for a Google Drive file or folder.",
                "parameters": {
                    "type": "object",
                    "required": ["file_id"],
                    "properties": {"file_id": {"type": "string"}, "account": acct_prop},
                },
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._drive_get_file,
            },
            {
                "name": "drive_read_file",
                "description": (
                    "Read a Google Drive file or export a Google Doc/Sheet/Slide "
                    "to plain text or CSV."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["file_id"],
                    "properties": {
                        "file_id": {"type": "string"},
                        "max_bytes": {"type": "integer", "default": 200000},
                        "export_mime_type": {"type": "string"},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._drive_read_file,
            },
            {
                "name": "drive_create_folder",
                "description": "Create a new folder in Google Drive.",
                "parameters": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": {"type": "string"},
                        "parent_id": {"type": "string"},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "write",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": False},
                "describe_approval": lambda args, _cwd: (
                    f"Create Google Drive folder\n"
                    f"Account: {sanitize_approval_line(self._account_tag(args))}\n"
                    f"Folder name: {sanitize_approval_line(args.get('name', '?'))}\n"
                    f"Parent folder: {sanitize_approval_line(args.get('parent_id') or 'root')}"
                ),
                "handler": self._drive_create_folder,
            },
            {
                "name": "drive_upload_file",
                "description": (
                    "Upload a local file (up to 100 MiB, multipart or resumable chunked) "
                    "or inline text to Google Drive."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Local file path to upload.",
                        },
                        "content": {
                            "type": "string",
                            "description": (
                                "Inline UTF-8 text content " "(mutually exclusive with file_path)."
                            ),
                        },
                        "name": {"type": "string", "description": "Target filename in Drive."},
                        "parent_id": {
                            "type": "string",
                            "description": "Optional parent folder ID.",
                        },
                        "mime_type": {"type": "string"},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "write",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": False},
                "describe_approval": lambda args, cwd: describe_upload_approval(
                    service="Google Drive",
                    account_tag=self._account_tag(args),
                    file_path=(
                        args.get("file_path") if isinstance(args.get("file_path"), str) else None
                    ),
                    content=args.get("content") if isinstance(args.get("content"), str) else None,
                    target_name=args.get("name") if isinstance(args.get("name"), str) else None,
                    target_folder=(
                        args.get("parent_id") if isinstance(args.get("parent_id"), str) else None
                    ),
                    cwd=cwd,
                ),
                "handler": self._drive_upload_file,
            },
            {
                "name": "drive_share_file",
                "description": (
                    "Share a Google Drive file with a user, group, domain, or link. "
                    "Requires explicit `account` when >=2 accounts are connected."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["file_id"],
                    "properties": {
                        "file_id": {"type": "string"},
                        "role": {
                            "type": "string",
                            "enum": ["reader", "commenter", "writer"],
                            "default": "reader",
                        },
                        "share_type": {
                            "type": "string",
                            "enum": ["user", "group", "domain", "anyone"],
                            "default": "user",
                        },
                        "email_address": {"type": "string"},
                        "domain": {"type": "string"},
                        "send_notification_email": {"type": "boolean", "default": True},
                        "message": {"type": "string"},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "exec",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": True},
                "describe_approval": lambda args, _cwd: (
                    "Share Google Drive file\n"
                    f"Account: {sanitize_approval_line(self._account_tag(args))}\n"
                    f"File ID: {sanitize_approval_line(args.get('file_id', '?'))}\n"
                    f"Role: {sanitize_approval_line(args.get('role') or 'reader')} | "
                    f"Type: {sanitize_approval_line(args.get('share_type') or 'user')}\n"
                    "Target: "
                    + sanitize_approval_line(
                        args.get("email_address") or args.get("domain") or "anyone with the link"
                    )
                    + (
                        f"\nMessage: {truncate_preview(str(args['message']))}"
                        if args.get("message")
                        else ""
                    )
                ),
                "handler": self._drive_share_file,
            },
        ]

    def tool_descriptors(self) -> Sequence[VirtualMcpToolDescriptor]:
        return tuple(
            VirtualMcpToolDescriptor(
                raw_name=spec["name"],
                description=spec["description"],
                parameters=spec["parameters"],
                approval_tier=spec["approval_tier"],
                mcp_annotations=spec.get("mcp_annotations"),
            )
            for spec in self._tool_specs()
        )

    def build_tools(self, include_intent: bool = True) -> list[AgentTool]:
        _ = include_intent
        tools: list[AgentTool] = []
        for spec in self._tool_specs():
            raw_name: str = spec["name"]
            handler: Callable[
                [dict[str, Any], ToolContext], Awaitable[tuple[str, dict[str, Any]]]
            ] = spec["handler"]

            def _make_exec(
                tool_name: str,
                fn: Callable[[dict[str, Any], ToolContext], Awaitable[tuple[str, dict[str, Any]]]],
            ) -> Callable[
                [
                    str,
                    dict[str, Any],
                    AbortSignal | None,
                    Callable[[AgentToolUpdate], None] | None,
                    ToolContext,
                ],
                Awaitable[ToolResult],
            ]:
                async def _execute(
                    tool_call_id: str,
                    args: dict[str, Any],
                    _signal: AbortSignal | None,
                    _on_update: Callable[[AgentToolUpdate], None] | None,
                    context: ToolContext,
                ) -> ToolResult:
                    try:
                        text, details = await fn(args, context)
                        return tool_ok(tool_call_id, tool_name, text, details=details)
                    except PluginAccountError as exc:
                        return tool_err(
                            tool_call_id,
                            tool_name,
                            str(exc),
                            details={"code": exc.code},
                        )
                    except PluginApiError as exc:
                        return tool_err(
                            tool_call_id,
                            tool_name,
                            str(exc),
                            details={"code": exc.code, "status_code": exc.status_code},
                        )
                    except Exception as exc:  # noqa: BLE001 — return model-recoverable tool error
                        return tool_err(
                            tool_call_id,
                            tool_name,
                            f"Google Workspace {tool_name} failed: {exc}",
                            details={"code": "unexpected_error"},
                        )

                return _execute

            tools.append(
                AgentTool(
                    name=raw_name,
                    label=f"Google Workspace: {raw_name}",
                    description=spec["description"],
                    parameters=spec["parameters"],
                    approval_tier=spec["approval_tier"],
                    call_approval_tier=spec.get("call_approval_tier"),
                    interruptible=bool(spec.get("interruptible", False)),
                    describe_approval=spec.get("describe_approval"),
                    mcp_annotations=spec.get("mcp_annotations"),
                    execute=_make_exec(raw_name, handler),
                )
            )
        return tools


__all__ = [
    "CALENDAR_API_BASE",
    "DRIVE_API_BASE",
    "DRIVE_RESUMABLE_CHUNK_BYTES",
    "DRIVE_SIMPLE_UPLOAD_LIMIT",
    "DRIVE_UPLOAD_BASE",
    "GMAIL_API_BASE",
    "GoogleWorkspaceVirtualServer",
]
