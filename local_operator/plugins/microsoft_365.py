"""Built-in native Microsoft 365 plugin (VirtualMcpServer).

Talks directly to Microsoft Graph v1.0 (``https://graph.microsoft.com/v1.0``)
over ``httpx.AsyncClient`` with zero heavy SDK dependencies (no ``msal``) and
zero subprocesses. Supports parallel Personal MSA (Outlook.com) and multiple
Work/School Entra ID accounts stored in ``auth.db`` under
``"plugin:microsoft-365"``, modular scope bundles, granular approval tiers, and
chunked OneDrive upload sessions up to 100 MiB.
"""

from __future__ import annotations

import base64
import ipaddress
import re
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, urlsplit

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
    validate_path_segment,
    validate_recipients,
)
from local_operator.plugins.accounts import (
    MICROSOFT_365_AUTH_PROVIDER,
    MICROSOFT_365_PLUGIN_ID,
    PluginAccountError,
    ResolvedPluginAccount,
    format_account_header,
    list_accounts,
    resolve_account,
)
from local_operator.providers.auth_store import AuthStore

GRAPH_API_BASE = "https://graph.microsoft.com/v1.0"

ONEDRIVE_SIMPLE_UPLOAD_LIMIT = 4 * 1024 * 1024  # 4 MiB simple PUT threshold
#: Microsoft Graph requires upload-session chunk sizes to be multiples of 320 KiB.
ONEDRIVE_CHUNK_MULTIPLE = 320 * 1024
ONEDRIVE_UPLOAD_CHUNK_BYTES = 10 * ONEDRIVE_CHUNK_MULTIPLE  # 3.2 MiB
ONEDRIVE_READ_HARD_MAX_BYTES = 5 * 1024 * 1024
GRAPH_SIMPLE_ATTACHMENT_MAX_BYTES = 3 * 1024 * 1024

_SCOPES_MAIL_READ = ("Mail.ReadWrite", "Mail.Read")
_SCOPES_MAIL_WRITE = ("Mail.ReadWrite",)
_SCOPES_MAIL_SEND = ("Mail.Send",)
_SCOPES_CALENDAR_READ = ("Calendars.ReadWrite", "Calendars.Read")
_SCOPES_CALENDAR_WRITE = ("Calendars.ReadWrite",)
_SCOPES_ONEDRIVE_READ = ("Files.ReadWrite", "Files.Read", "Files.ReadWrite.All", "Files.Read.All")
_SCOPES_ONEDRIVE_WRITE = ("Files.ReadWrite", "Files.ReadWrite.All")
_SCOPES_SHAREPOINT_READ = ("Sites.Read.All", "Sites.ReadWrite.All")


_DRIVE_PATH_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


def _q(segment: Any, *, field_name: str = "id") -> str:
    return validate_path_segment(segment, field_name=field_name)


def _encode_drive_path(raw_path: str) -> str:
    if not isinstance(raw_path, str):
        raise PluginApiError("OneDrive path must be a string.", code="invalid_args")
    if "\\" in raw_path or _DRIVE_PATH_CONTROL_RE.search(raw_path):
        raise PluginApiError(
            f"OneDrive path {raw_path!r} must not contain backslashes or control characters.",
            code="invalid_args",
        )
    parts = [seg for seg in raw_path.strip().strip("/").split("/") if seg]
    if not parts:
        raise PluginApiError("OneDrive path must not be empty.", code="invalid_args")
    if any(seg in (".", "..") for seg in parts):
        raise PluginApiError(
            f"OneDrive path {raw_path!r} must not contain '.' or '..' traversal segments.",
            code="invalid_args",
        )
    return "/".join(quote(seg, safe="") for seg in parts)


def _escape_odata_search(value: str) -> str:
    # OData function parameter string literal uses doubled single quotes.
    return quote(value.replace("'", "''"), safe="")


def _format_graph_recipients(addresses: Sequence[str]) -> list[dict[str, Any]]:
    return [{"emailAddress": {"address": addr}} for addr in addresses]


def _extract_graph_addr(recipient_obj: Any) -> str:
    if not isinstance(recipient_obj, dict):
        return ""
    ea = recipient_obj.get("emailAddress")
    if not isinstance(ea, dict):
        return ""
    name = str(ea.get("name") or "").strip()
    addr = str(ea.get("address") or "").strip()
    if name and addr and name.lower() != addr.lower():
        return f"{name} <{addr}>"
    return addr or name


def _has_attendees(args: dict[str, Any]) -> bool:
    raw = args.get("attendees")
    if isinstance(raw, list):
        return any(isinstance(x, str) and x.strip() for x in raw)
    if isinstance(raw, str):
        return bool(raw.strip())
    return False


def _calendar_approval_tier(args: dict[str, Any]) -> Literal["read", "write", "exec"]:
    return "exec" if _has_attendees(args) else "write"


def _validate_presigned_url(url: str, *, label: str) -> str:
    raw = url.strip()
    parsed = urlsplit(raw)
    if parsed.scheme != "https":
        raise PluginApiError(
            f"Refused unsafe {label} URL: only https:// is allowed.",
            code="unsafe_url",
        )
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise PluginApiError(
            f"Refused unsafe {label} URL containing embedded credentials.",
            code="unsafe_url",
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise PluginApiError(
            f"Refused unsafe {label} URL with invalid port.",
            code="unsafe_url",
        ) from exc
    if port is not None and port != 443:
        raise PluginApiError(
            f"Refused unsafe {label} URL with non-standard port.",
            code="unsafe_url",
        )
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or host == "localhost" or host.endswith(".localhost"):
        raise PluginApiError(f"Refused unsafe {label} URL host.", code="unsafe_url")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and (
        ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_unspecified or ip.is_reserved
    ):
        raise PluginApiError(
            f"Refused unsafe {label} URL targeting non-public IP address.",
            code="unsafe_url",
        )
    return raw


class Microsoft365VirtualServer:
    """In-process ``VirtualMcpServer`` exposing Outlook Mail, Calendar, OneDrive, SharePoint."""

    name: str = MICROSOFT_365_PLUGIN_ID

    def __init__(
        self,
        *,
        config_root: Path | None = None,
        auth_store: AuthStore | None = None,
        http_client: httpx.AsyncClient | None = None,
        simple_upload_limit_bytes: int = ONEDRIVE_SIMPLE_UPLOAD_LIMIT,
        upload_chunk_bytes: int = ONEDRIVE_UPLOAD_CHUNK_BYTES,
    ) -> None:
        self._config_root = config_root
        self._auth_store = auth_store
        self._http_client = http_client
        self._simple_upload_limit_bytes = simple_upload_limit_bytes
        self._upload_chunk_bytes = upload_chunk_bytes

    @property
    def config_root(self) -> Path | None:
        """The profile whose settings and grants govern this instance."""
        return self._config_root

    def status(self) -> VirtualServerStatus:
        """Compute synchronous status from ``auth.db`` without network I/O."""
        accounts = list_accounts(
            MICROSOFT_365_AUTH_PROVIDER,
            config_root=self._config_root,
            auth_store=self._auth_store,
        )
        if any(acct.status == "connected" for acct in accounts):
            return "connected"
        return "auth-required"

    def _account_tag(self, args: dict[str, Any]) -> str:
        return resolve_account_tag_best_effort(
            MICROSOFT_365_AUTH_PROVIDER,
            args.get("account"),
            config_root=self._config_root,
            auth_store=self._auth_store,
        )

    async def _raw_http_request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float = API_HTTP_TIMEOUT_S,
    ) -> httpx.Response:
        if self._http_client is not None:
            return await self._http_client.request(
                method,
                url,
                params=params,
                json=json_body,
                content=content,
                headers=headers,
                follow_redirects=False,
            )
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            return await client.request(
                method,
                url,
                params=params,
                json=json_body,
                content=content,
                headers=headers,
                follow_redirects=False,
            )

    async def _graph_call(
        self,
        resolved: ResolvedPluginAccount,
        *,
        method: str,
        path: str,
        missing_bundle: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float = API_HTTP_TIMEOUT_S,
    ) -> httpx.Response:
        url = path if path.startswith(("https://", "http://")) else f"{GRAPH_API_BASE}{path}"

        async def _send(token: str) -> httpx.Response:
            req_headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
            if headers:
                req_headers.update(headers)
            return await self._raw_http_request(
                method,
                url,
                params=params,
                json_body=json_body,
                content=content,
                headers=req_headers,
                timeout_s=timeout_s,
            )

        return await request_with_auth_retry(
            auth_provider=MICROSOFT_365_AUTH_PROVIDER,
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
            MICROSOFT_365_AUTH_PROVIDER,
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
    # Accounts
    # ------------------------------------------------------------------

    async def _list_accounts(
        self, _args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        accounts = list_accounts(
            MICROSOFT_365_AUTH_PROVIDER,
            config_root=self._config_root,
            auth_store=self._auth_store,
        )
        if not accounts:
            return (
                "No Microsoft 365 accounts are currently connected. Sign in via /plugins or "
                "`lop plugins auth microsoft-365 add`.",
                {"accounts": []},
            )
        lines = [f"Connected Microsoft 365 accounts ({len(accounts)}):"]
        for acct in accounts:
            default_mark = " [default]" if acct.is_default else ""
            bundles = ", ".join(acct.bundles) if acct.bundles else "none"
            tenant = acct.tenant_id or "unknown"
            lines.append(
                f"- {acct.display_tag}{default_mark} | id={acct.account_id} | "
                f"type={acct.account_type} | tenant={tenant} | status={acct.status} | "
                f"bundles={bundles}"
            )
        return "\n".join(lines), {"accounts": [a.model_dump(mode="json") for a in accounts]}

    # ------------------------------------------------------------------
    # Outlook Mail
    # ------------------------------------------------------------------

    async def _mail_search(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_MAIL_READ, missing_bundle="mail_read_draft"
        )
        query = str(args.get("query") or "").strip()
        raw_folder_id = args.get("folder_id")
        has_folder_id = raw_folder_id is not None and raw_folder_id != ""
        max_results = max(1, min(int(args.get("max_results") or 10), 50))

        path = (
            f"/me/mailFolders/{_q(raw_folder_id, field_name='folder_id')}/messages"
            if has_folder_id
            else "/me/messages"
        )
        params: dict[str, Any] = {
            "$top": max_results,
            "$select": (
                "id,subject,from,toRecipients,receivedDateTime," "isRead,hasAttachments,bodyPreview"
            ),
        }
        extra_headers: dict[str, str] = {}
        if query:
            cleaned_q = query.replace('"', "'")
            params["$search"] = f'"{cleaned_q}"'
            extra_headers["ConsistencyLevel"] = "eventual"
        else:
            params["$orderby"] = "receivedDateTime desc"

        resp = await self._graph_call(
            resolved,
            method="GET",
            path=path,
            params=params,
            headers=extra_headers or None,
            missing_bundle="mail_read_draft",
        )
        items = resp.json().get("value") or []
        header = format_account_header(resolved)
        if not items:
            return (
                f"{header}\nNo Outlook messages matched.",
                {"account": resolved.summary.account_id, "messages": []},
            )

        lines = [header, f"Found {len(items)} Outlook message(s):"]
        for msg in items:
            sender = _extract_graph_addr(msg.get("from"))
            lines.append(
                f"- [{msg.get('id', '')}] {msg.get('subject') or '(no subject)'} | "
                f"From: {sender} | Date: {msg.get('receivedDateTime', '')}\n"
                f"  Preview: {truncate_preview(str(msg.get('bodyPreview') or ''), 160)}"
            )
        return "\n".join(lines), {"account": resolved.summary.account_id, "messages": items}

    async def _mail_get_message(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_MAIL_READ, missing_bundle="mail_read_draft"
        )
        message_seg = _q(args.get("message_id"), field_name="message_id")
        message_id = str(args["message_id"]).strip()
        max_chars = max(500, min(int(args.get("max_body_chars") or 20000), 100000))

        resp = await self._graph_call(
            resolved,
            method="GET",
            path=f"/me/messages/{message_seg}",
            headers={"Prefer": 'outlook.body-content-type="text"'},
            missing_bundle="mail_read_draft",
        )
        msg = resp.json()
        body_obj = msg.get("body") if isinstance(msg.get("body"), dict) else {}
        body_content = str(body_obj.get("content") or "")
        if str(body_obj.get("contentType") or "").lower() == "html":
            body_content = strip_html_basic(body_content)
        if len(body_content) > max_chars:
            body_content = body_content[:max_chars] + f"\n... (truncated at {max_chars} chars)"

        to_list = [_extract_graph_addr(r) for r in (msg.get("toRecipients") or [])]
        cc_list = [_extract_graph_addr(r) for r in (msg.get("ccRecipients") or [])]
        lines = [
            format_account_header(resolved),
            f"Message ID: {msg.get('id', message_id)}",
            f"From: {_extract_graph_addr(msg.get('from'))}",
            f"To: {', '.join(to_list)}",
        ]
        if cc_list:
            lines.append(f"CC: {', '.join(cc_list)}")
        lines.append(f"Date: {msg.get('receivedDateTime', '')}")
        lines.append(f"Subject: {msg.get('subject') or '(no subject)'}")
        lines.append("")
        lines.append(body_content or str(msg.get("bodyPreview") or "(empty body)"))
        return "\n".join(lines), {"account": resolved.summary.account_id, "message": msg}

    async def _mail_list_folders(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_MAIL_READ, missing_bundle="mail_read_draft"
        )
        resp = await self._graph_call(
            resolved,
            method="GET",
            path="/me/mailFolders",
            params={"$top": 100},
            missing_bundle="mail_read_draft",
        )
        folders = resp.json().get("value") or []
        lines = [format_account_header(resolved), f"Outlook mail folders ({len(folders)}):"]
        for fld in folders:
            lines.append(
                f"- {fld.get('displayName', '')} (id={fld.get('id', '')}, "
                f"unread={fld.get('unreadItemCount', 0)}, total={fld.get('totalItemCount', 0)})"
            )
        return "\n".join(lines), {"account": resolved.summary.account_id, "folders": folders}

    async def _mail_create_draft(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_MAIL_WRITE, missing_bundle="mail_read_draft"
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

        payload: dict[str, Any] = {
            "subject": subject,
            "body": {
                "contentType": "HTML" if args.get("html") else "Text",
                "content": body,
            },
            "toRecipients": _format_graph_recipients(to),
        }
        if cc:
            payload["ccRecipients"] = _format_graph_recipients(cc)
        if bcc:
            payload["bccRecipients"] = _format_graph_recipients(bcc)

        resp = await self._graph_call(
            resolved,
            method="POST",
            path="/me/messages",
            json_body=payload,
            missing_bundle="mail_read_draft",
        )
        draft = resp.json()
        return (
            f"{format_account_header(resolved)}\nCreated Outlook draft {draft.get('id', '')} "
            f"(To: {', '.join(to)} | Subject: {subject or '(no subject)'}).",
            {"account": resolved.summary.account_id, "draft": draft},
        )

    async def _mail_update_draft(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_MAIL_WRITE, missing_bundle="mail_read_draft"
        )
        message_seg = _q(args.get("message_id"), field_name="message_id")
        message_id = str(args["message_id"]).strip()

        patch: dict[str, Any] = {}
        if args.get("subject") is not None:
            patch["subject"] = validate_header_value(args["subject"], field_name="subject")
        if args.get("body") is not None:
            patch["body"] = {
                "contentType": "HTML" if args.get("html") else "Text",
                "content": str(args["body"]),
            }
        if args.get("to") is not None:
            patch["toRecipients"] = _format_graph_recipients(
                validate_recipients(args["to"], field_name="to")
            )
        if args.get("cc") is not None:
            patch["ccRecipients"] = _format_graph_recipients(
                validate_recipients(args["cc"], field_name="cc")
            )
        if args.get("bcc") is not None:
            patch["bccRecipients"] = _format_graph_recipients(
                validate_recipients(args["bcc"], field_name="bcc")
            )
        if not patch:
            raise PluginApiError("Provide at least one field to update.", code="invalid_args")

        resp = await self._graph_call(
            resolved,
            method="PATCH",
            path=f"/me/messages/{message_seg}",
            json_body=patch,
            missing_bundle="mail_read_draft",
        )
        updated = resp.json()
        updated_id = updated.get("id", message_id)
        return (
            f"{format_account_header(resolved)}\nUpdated Outlook draft {updated_id}.",
            {"account": resolved.summary.account_id, "draft": updated},
        )

    async def _mail_move_message(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_MAIL_WRITE, missing_bundle="mail_read_draft"
        )
        message_seg = _q(args.get("message_id"), field_name="message_id")
        message_id = str(args["message_id"]).strip()
        dest_id = validate_header_value(
            args.get("destination_folder_id"), field_name="destination_folder_id"
        )
        if not dest_id:
            raise PluginApiError(
                "`message_id` and `destination_folder_id` are required.",
                code="invalid_args",
            )

        resp = await self._graph_call(
            resolved,
            method="POST",
            path=f"/me/messages/{message_seg}/move",
            json_body={"destinationId": dest_id},
            missing_bundle="mail_read_draft",
        )
        moved = resp.json()
        return (
            f"{format_account_header(resolved)}\nMoved message {message_id} to folder {dest_id} "
            f"(new id={moved.get('id', '')}).",
            {"account": resolved.summary.account_id, "message": moved},
        )

    async def _mail_send_message(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args,
            acceptable_scopes=_SCOPES_MAIL_SEND,
            missing_bundle="mail_send",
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
        raw_atts = normalize_string_list(args.get("attachments"), field_name="attachments")

        approval_text = describe_email_approval(
            action="Send Outlook email",
            from_account=resolved.summary.display_tag,
            to=to,
            cc=cc,
            bcc=bcc,
            subject=subject,
            attachments=raw_atts,
            body=body,
        )
        refusal = await enforce_send_safety_policy(
            MICROSOFT_365_PLUGIN_ID,
            tool_name="mail_send_message",
            approval_text=approval_text,
            context=ctx,
            config_root=self._config_root,
        )
        if refusal is not None:
            raise PluginApiError(refusal, code="send_refused")

        message: dict[str, Any] = {
            "subject": subject,
            "body": {
                "contentType": "HTML" if args.get("html") else "Text",
                "content": body,
            },
            "toRecipients": _format_graph_recipients(to),
        }
        if cc:
            message["ccRecipients"] = _format_graph_recipients(cc)
        if bcc:
            message["bccRecipients"] = _format_graph_recipients(bcc)

        attachments = resolve_attachment_files(
            raw_atts,
            cwd=ctx.cwd,
            confinement_root=ctx.confinement_root,
            max_total_bytes=GRAPH_SIMPLE_ATTACHMENT_MAX_BYTES,
        )
        if attachments:
            message["attachments"] = [
                {
                    "@odata.type": "#microsoft.graph.fileAttachment",
                    "name": filename,
                    "contentType": mime_type,
                    "contentBytes": base64.b64encode(raw_bytes).decode("ascii"),
                }
                for filename, mime_type, raw_bytes in attachments
            ]

        save_to_sent = bool(args.get("save_to_sent_items", True))
        await self._graph_call(
            resolved,
            method="POST",
            path="/me/sendMail",
            json_body={"message": message, "saveToSentItems": save_to_sent},
            missing_bundle="mail_send",
        )
        return (
            f"{format_account_header(resolved)}\nSent Outlook email to {', '.join(to)} "
            f"(Subject: {subject or '(no subject)'}).",
            {"account": resolved.summary.account_id, "sent": True, "to": to, "subject": subject},
        )

    async def _mail_send_draft(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args,
            acceptable_scopes=_SCOPES_MAIL_SEND,
            missing_bundle="mail_send",
            require_explicit_when_multiple=True,
        )
        message_seg = _q(args.get("message_id"), field_name="message_id")
        message_id = str(args["message_id"]).strip()

        approval_text = describe_email_approval(
            action="Send existing Outlook draft",
            from_account=resolved.summary.display_tag,
            extra_lines=(f"Draft message ID: {message_id}",),
        )
        refusal = await enforce_send_safety_policy(
            MICROSOFT_365_PLUGIN_ID,
            tool_name="mail_send_draft",
            approval_text=approval_text,
            context=ctx,
            config_root=self._config_root,
        )
        if refusal is not None:
            raise PluginApiError(refusal, code="send_refused")

        await self._graph_call(
            resolved,
            method="POST",
            path=f"/me/messages/{message_seg}/send",
            missing_bundle="mail_send",
        )
        return (
            f"{format_account_header(resolved)}\nSent Outlook draft {message_id}.",
            {"account": resolved.summary.account_id, "sent": True, "message_id": message_id},
        )

    async def _mail_reply_message(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args,
            acceptable_scopes=_SCOPES_MAIL_SEND,
            missing_bundle="mail_send",
            require_explicit_when_multiple=True,
        )
        message_seg = _q(args.get("message_id"), field_name="message_id")
        message_id = str(args["message_id"]).strip()
        comment = str(args.get("comment") or "")
        reply_all = bool(args.get("reply_all"))

        approval_text = describe_email_approval(
            action="Reply all to Outlook email" if reply_all else "Reply to Outlook email",
            from_account=resolved.summary.display_tag,
            body=comment,
            extra_lines=(f"Message ID: {message_id}",),
        )
        refusal = await enforce_send_safety_policy(
            MICROSOFT_365_PLUGIN_ID,
            tool_name="mail_reply_message",
            approval_text=approval_text,
            context=ctx,
            config_root=self._config_root,
        )
        if refusal is not None:
            raise PluginApiError(refusal, code="send_refused")

        endpoint = "replyAll" if reply_all else "reply"
        await self._graph_call(
            resolved,
            method="POST",
            path=f"/me/messages/{message_seg}/{endpoint}",
            json_body={"comment": comment},
            missing_bundle="mail_send",
        )
        return (
            f"{format_account_header(resolved)}\nSent {'reply-all' if reply_all else 'reply'} "
            f"to Outlook message {message_id}.",
            {"account": resolved.summary.account_id, "sent": True, "reply_all": reply_all},
        )

    # ------------------------------------------------------------------
    # Outlook Calendar
    # ------------------------------------------------------------------

    async def _calendar_list_calendars(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_CALENDAR_READ, missing_bundle="calendar"
        )
        resp = await self._graph_call(
            resolved,
            method="GET",
            path="/me/calendars",
            missing_bundle="calendar",
        )
        items = resp.json().get("value") or []
        lines = [format_account_header(resolved), f"Outlook calendars ({len(items)}):"]
        for cal in items:
            default_mark = " [default]" if cal.get("isDefaultCalendar") else ""
            lines.append(f"- {cal.get('name', '')}{default_mark} (id={cal.get('id', '')})")
        return "\n".join(lines), {"account": resolved.summary.account_id, "calendars": items}

    async def _calendar_list_events(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_CALENDAR_READ, missing_bundle="calendar"
        )
        raw_cal = args.get("calendar_id")
        has_cal = raw_cal is not None and raw_cal != ""
        start_dt = str(args.get("start_datetime") or "").strip()
        end_dt = str(args.get("end_datetime") or "").strip()
        max_results = max(1, min(int(args.get("max_results") or 25), 100))

        base_prefix = f"/me/calendars/{_q(raw_cal, field_name='calendar_id')}" if has_cal else "/me"
        params: dict[str, Any] = {"$top": max_results}
        if start_dt and end_dt:
            path = f"{base_prefix}/calendarView"
            params["startDateTime"] = start_dt
            params["endDateTime"] = end_dt
            params["$orderby"] = "start/dateTime asc"
        else:
            path = f"{base_prefix}/events"
            params["$orderby"] = "start/dateTime asc"

        resp = await self._graph_call(
            resolved,
            method="GET",
            path=path,
            params=params,
            missing_bundle="calendar",
        )
        items = resp.json().get("value") or []
        header = format_account_header(resolved)
        if not items:
            return (
                f"{header}\nNo Outlook calendar events found.",
                {"account": resolved.summary.account_id, "events": []},
            )

        lines = [header, f"Outlook calendar events ({len(items)}):"]
        for ev in items:
            st = (ev.get("start") or {}).get("dateTime", "")
            en = (ev.get("end") or {}).get("dateTime", "")
            attendees = [_extract_graph_addr(a) for a in (ev.get("attendees") or [])]
            att_note = f" | Attendees: {', '.join(attendees)}" if attendees else ""
            ev_id = ev.get("id", "")
            ev_subj = ev.get("subject") or "(no title)"
            lines.append(f"- [{ev_id}] {ev_subj} | {st} -> {en}{att_note}")
        return "\n".join(lines), {"account": resolved.summary.account_id, "events": items}

    async def _calendar_get_event(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_CALENDAR_READ, missing_bundle="calendar"
        )
        event_seg = _q(args.get("event_id"), field_name="event_id")
        event_id = str(args["event_id"]).strip()
        raw_cal = args.get("calendar_id")
        has_cal = raw_cal is not None and raw_cal != ""
        path = (
            f"/me/calendars/{_q(raw_cal, field_name='calendar_id')}/events/{event_seg}"
            if has_cal
            else f"/me/events/{event_seg}"
        )

        resp = await self._graph_call(
            resolved,
            method="GET",
            path=path,
            missing_bundle="calendar",
        )
        ev = resp.json()
        st = (ev.get("start") or {}).get("dateTime", "")
        en = (ev.get("end") or {}).get("dateTime", "")
        loc = (ev.get("location") or {}).get("displayName", "")
        attendees = [_extract_graph_addr(a) for a in (ev.get("attendees") or [])]
        body_text = str((ev.get("body") or {}).get("content") or "")
        if str((ev.get("body") or {}).get("contentType") or "").lower() == "html":
            body_text = strip_html_basic(body_text)

        lines = [
            format_account_header(resolved),
            f"Event ID: {ev.get('id', event_id)}",
            f"Subject: {ev.get('subject') or '(no title)'}",
            f"When: {st} -> {en}",
        ]
        if loc:
            lines.append(f"Location: {loc}")
        if attendees:
            lines.append(f"Attendees: {', '.join(attendees)}")
        if body_text:
            lines.append(f"Body:\n{body_text}")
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
        subject = str(args.get("subject") or "").strip()
        start = str(args.get("start") or "").strip()
        end = str(args.get("end") or "").strip()
        if not subject or not start or not end:
            raise PluginApiError("`subject`, `start`, and `end` are required.", code="invalid_args")

        tz = str(args.get("timezone") or "UTC").strip()
        attendees = validate_recipients(args.get("attendees"), field_name="attendees")
        raw_cal = args.get("calendar_id")
        has_cal = raw_cal is not None and raw_cal != ""
        path = (
            f"/me/calendars/{_q(raw_cal, field_name='calendar_id')}/events"
            if has_cal
            else "/me/events"
        )
        if attendees:
            approval_text = self._describe_calendar_write(
                "Create Outlook calendar event", args, ctx.cwd
            )
            refusal = await enforce_send_safety_policy(
                MICROSOFT_365_PLUGIN_ID,
                tool_name="calendar_create_event",
                approval_text=approval_text,
                context=ctx,
                config_root=self._config_root,
            )
            if refusal is not None:
                raise PluginApiError(refusal, code="send_refused")

        payload: dict[str, Any] = {
            "subject": subject,
            "start": {"dateTime": start, "timeZone": tz},
            "end": {"dateTime": end, "timeZone": tz},
        }
        if args.get("is_all_day"):
            payload["isAllDay"] = True
        if args.get("body"):
            payload["body"] = {"contentType": "Text", "content": str(args["body"])}
        if args.get("location"):
            payload["location"] = {"displayName": str(args["location"])}
        if attendees:
            payload["attendees"] = [
                {"emailAddress": {"address": email}, "type": "required"} for email in attendees
            ]

        resp = await self._graph_call(
            resolved,
            method="POST",
            path=path,
            json_body=payload,
            missing_bundle="calendar",
        )
        created = resp.json()
        return (
            f"{format_account_header(resolved)}\nCreated Outlook calendar event "
            f"{created.get('id', '')}: {created.get('subject', subject)} ({start} -> {end}).",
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
        event_seg = _q(args.get("event_id"), field_name="event_id")
        event_id = str(args["event_id"]).strip()
        raw_cal = args.get("calendar_id")
        has_cal = raw_cal is not None and raw_cal != ""
        path = (
            f"/me/calendars/{_q(raw_cal, field_name='calendar_id')}/events/{event_seg}"
            if has_cal
            else f"/me/events/{event_seg}"
        )

        attendees = (
            validate_recipients(args.get("attendees"), field_name="attendees")
            if "attendees" in args
            else []
        )
        if attendees:
            approval_text = self._describe_calendar_write(
                "Update Outlook calendar event", args, ctx.cwd
            )
            refusal = await enforce_send_safety_policy(
                MICROSOFT_365_PLUGIN_ID,
                tool_name="calendar_update_event",
                approval_text=approval_text,
                context=ctx,
                config_root=self._config_root,
            )
            if refusal is not None:
                raise PluginApiError(refusal, code="send_refused")

        tz = str(args.get("timezone") or "UTC").strip()
        patch: dict[str, Any] = {}
        if args.get("subject") is not None:
            patch["subject"] = str(args["subject"])
        if args.get("start"):
            patch["start"] = {"dateTime": str(args["start"]).strip(), "timeZone": tz}
        if args.get("end"):
            patch["end"] = {"dateTime": str(args["end"]).strip(), "timeZone": tz}
        if args.get("body") is not None:
            patch["body"] = {"contentType": "Text", "content": str(args["body"])}
        if args.get("location") is not None:
            patch["location"] = {"displayName": str(args["location"])}
        if "attendees" in args and args.get("attendees") is not None:
            patch["attendees"] = [
                {"emailAddress": {"address": email}, "type": "required"} for email in attendees
            ]
        if not patch:
            raise PluginApiError("Provide at least one field to update.", code="invalid_args")

        resp = await self._graph_call(
            resolved,
            method="PATCH",
            path=path,
            json_body=patch,
            missing_bundle="calendar",
        )
        updated = resp.json()
        return (
            f"{format_account_header(resolved)}\nUpdated Outlook calendar event "
            f"{updated.get('id', event_id)}.",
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
        event_seg = _q(args.get("event_id"), field_name="event_id")
        event_id = str(args["event_id"]).strip()
        raw_cal = args.get("calendar_id")
        has_cal = raw_cal is not None and raw_cal != ""
        path = (
            f"/me/calendars/{_q(raw_cal, field_name='calendar_id')}/events/{event_seg}"
            if has_cal
            else f"/me/events/{event_seg}"
        )
        calendar_id = str(raw_cal).strip() if has_cal else ""

        approval_text = (
            f"Delete Outlook calendar event\n"
            f"Account: {sanitize_approval_line(resolved.summary.display_tag)}\n"
            f"Calendar: {sanitize_approval_line(calendar_id or 'default')}\n"
            f"Event ID: {sanitize_approval_line(event_id)}"
        )
        refusal = await enforce_send_safety_policy(
            MICROSOFT_365_PLUGIN_ID,
            tool_name="calendar_delete_event",
            approval_text=approval_text,
            context=ctx,
            config_root=self._config_root,
        )
        if refusal is not None:
            raise PluginApiError(refusal, code="send_refused")

        await self._graph_call(
            resolved,
            method="DELETE",
            path=path,
            missing_bundle="calendar",
        )
        return (
            f"{format_account_header(resolved)}\nDeleted Outlook calendar event {event_id}.",
            {"account": resolved.summary.account_id, "deleted": True, "event_id": event_id},
        )

    # ------------------------------------------------------------------
    # OneDrive & SharePoint
    # ------------------------------------------------------------------

    async def _onedrive_search(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_ONEDRIVE_READ, missing_bundle="onedrive"
        )
        query = str(args.get("query") or "").strip()
        if not query:
            raise PluginApiError("`query` is required.", code="invalid_args")
        max_results = max(1, min(int(args.get("max_results") or 25), 100))

        escaped = _escape_odata_search(query)
        resp = await self._graph_call(
            resolved,
            method="GET",
            path=f"/me/drive/root/search(q='{escaped}')",
            params={"$top": max_results},
            missing_bundle="onedrive",
        )
        items = resp.json().get("value") or []
        header = format_account_header(resolved)
        if not items:
            return (
                f"{header}\nNo OneDrive items matched {query!r}.",
                {"account": resolved.summary.account_id, "items": []},
            )

        lines = [header, f"Found {len(items)} OneDrive item(s):"]
        for item in items:
            kind = "folder" if "folder" in item else "file"
            size_str = (
                format_byte_size(int(item["size"])) if item.get("size") is not None else "n/a"
            )
            lines.append(
                f"- [{item.get('id', '')}] {item.get('name', '')} ({kind}, {size_str}) | "
                f"modified={item.get('lastModifiedDateTime', '')}"
            )
        return "\n".join(lines), {"account": resolved.summary.account_id, "items": items}

    async def _onedrive_list_children(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_ONEDRIVE_READ, missing_bundle="onedrive"
        )
        raw_item_id = args.get("item_id")
        raw_rel_path = args.get("path")
        has_item_id = raw_item_id is not None and raw_item_id != ""
        has_rel_path = raw_rel_path is not None and raw_rel_path != ""
        max_results = max(1, min(int(args.get("max_results") or 50), 200))

        if has_item_id:
            endpoint = f"/me/drive/items/{_q(raw_item_id, field_name='item_id')}/children"
        elif has_rel_path:
            endpoint = f"/me/drive/root:/{_encode_drive_path(str(raw_rel_path))}:/children"
        else:
            endpoint = "/me/drive/root/children"

        resp = await self._graph_call(
            resolved,
            method="GET",
            path=endpoint,
            params={"$top": max_results},
            missing_bundle="onedrive",
        )
        items = resp.json().get("value") or []
        header = format_account_header(resolved)
        if not items:
            return (
                f"{header}\nOneDrive folder is empty.",
                {"account": resolved.summary.account_id, "items": []},
            )

        lines = [header, f"OneDrive children ({len(items)}):"]
        for item in items:
            kind = "folder" if "folder" in item else "file"
            size_str = (
                format_byte_size(int(item["size"])) if item.get("size") is not None else "n/a"
            )
            lines.append(f"- [{item.get('id', '')}] {item.get('name', '')} ({kind}, {size_str})")
        return "\n".join(lines), {"account": resolved.summary.account_id, "items": items}

    async def _onedrive_get_item(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_ONEDRIVE_READ, missing_bundle="onedrive"
        )
        raw_item_id = args.get("item_id")
        raw_rel_path = args.get("path")
        has_item_id = raw_item_id is not None and raw_item_id != ""
        has_rel_path = raw_rel_path is not None and raw_rel_path != ""
        if not has_item_id and not has_rel_path:
            raise PluginApiError("Provide either `item_id` or `path`.", code="invalid_args")

        endpoint = (
            f"/me/drive/items/{_q(raw_item_id, field_name='item_id')}"
            if has_item_id
            else f"/me/drive/root:/{_encode_drive_path(str(raw_rel_path))}"
        )
        resp = await self._graph_call(
            resolved,
            method="GET",
            path=endpoint,
            missing_bundle="onedrive",
        )
        item = resp.json()
        size_str = format_byte_size(int(item["size"])) if item.get("size") is not None else "n/a"
        lines = [
            format_account_header(resolved),
            f"Item ID: {item.get('id', '')}",
            f"Name: {item.get('name', '')}",
            f"Type: {'folder' if 'folder' in item else 'file'}",
            f"Size: {size_str}",
            f"Modified: {item.get('lastModifiedDateTime', '')}",
        ]
        if item.get("webUrl"):
            lines.append(f"URL: {item['webUrl']}")
        return "\n".join(lines), {"account": resolved.summary.account_id, "item": item}

    async def _onedrive_read_file(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_ONEDRIVE_READ, missing_bundle="onedrive"
        )
        raw_item_id = args.get("item_id")
        raw_rel_path = args.get("path")
        has_item_id = raw_item_id is not None and raw_item_id != ""
        has_rel_path = raw_rel_path is not None and raw_rel_path != ""
        if not has_item_id and not has_rel_path:
            raise PluginApiError("Provide either `item_id` or `path`.", code="invalid_args")
        max_bytes = max(
            1024, min(int(args.get("max_bytes") or 200_000), ONEDRIVE_READ_HARD_MAX_BYTES)
        )

        if has_item_id:
            item_seg = _q(raw_item_id, field_name="item_id")
            base_endpoint = f"/me/drive/items/{item_seg}"
            content_endpoint = f"/me/drive/items/{item_seg}/content"
        else:
            encoded_path = _encode_drive_path(str(raw_rel_path))
            base_endpoint = f"/me/drive/root:/{encoded_path}"
            content_endpoint = f"/me/drive/root:/{encoded_path}:/content"
        meta_resp = await self._graph_call(
            resolved,
            method="GET",
            path=base_endpoint,
            missing_bundle="onedrive",
        )
        meta = meta_resp.json()
        if "folder" in meta:
            raise PluginApiError(
                f"OneDrive item {meta.get('name', '')!r} is a folder; use onedrive_list_children.",
                code="invalid_args",
            )
        raw_size = meta.get("size")
        if raw_size is not None and int(raw_size) > max_bytes:
            raise PluginApiError(
                f"OneDrive file {meta.get('name', '')!r} is {format_byte_size(int(raw_size))}, "
                f"exceeding max_bytes={format_byte_size(max_bytes)}.",
                code="file_too_large",
            )

        dl_resp = await self._graph_call(
            resolved,
            method="GET",
            path=content_endpoint,
            headers={"Accept": "*/*"},
            missing_bundle="onedrive",
        )
        # Follow Graph's pre-authenticated 302 download redirect WITHOUT sending
        # the Graph Bearer token to external blob storage hosts.
        if dl_resp.status_code in (301, 302, 303, 307, 308):
            loc = dl_resp.headers.get("Location") or dl_resp.headers.get("location")
            if not loc:
                raise PluginApiError("OneDrive download redirect omitted Location header.")
            safe_loc = _validate_presigned_url(loc, label="OneDrive download")
            try:
                dl_resp = await self._raw_http_request("GET", safe_loc, headers={"Accept": "*/*"})
            except httpx.HTTPError as exc:
                # Never include safe_loc or str(exc) — pre-signed URLs carry query secrets.
                raise PluginApiError(
                    f"Network error downloading OneDrive file ({type(exc).__name__}).",
                    code="network_error",
                ) from exc
            if not (200 <= dl_resp.status_code < 300):
                raise PluginApiError(
                    f"OneDrive file download failed (HTTP {dl_resp.status_code}).",
                    code="download_failed",
                    status_code=dl_resp.status_code,
                )

        raw_bytes = dl_resp.content
        truncated = False
        if len(raw_bytes) > max_bytes:
            raw_bytes = raw_bytes[:max_bytes]
            truncated = True
        if b"\x00" in raw_bytes[:4096]:
            return (
                f"{format_account_header(resolved)}\nOneDrive file {meta.get('name', '')!r} "
                f"({format_byte_size(len(raw_bytes))}) appears to be binary.",
                {"account": resolved.summary.account_id, "item": meta, "binary": True},
            )
        text = raw_bytes.decode("utf-8", errors="replace")
        suffix = f"\n... (truncated at {max_bytes} bytes)" if truncated else ""
        return (
            f"{format_account_header(resolved)}\nFile: {meta.get('name', '')}\n\n{text}{suffix}",
            {"account": resolved.summary.account_id, "item": meta, "truncated": truncated},
        )

    async def _onedrive_create_folder(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_ONEDRIVE_WRITE, missing_bundle="onedrive"
        )
        _q(args.get("name"), field_name="name")
        name = str(args["name"]).strip()
        raw_parent_id = args.get("parent_id")
        raw_parent_path = args.get("parent_path")
        has_parent_id = raw_parent_id is not None and raw_parent_id != ""
        has_parent_path = raw_parent_path is not None and raw_parent_path != ""
        conflict = str(args.get("conflict_behavior") or "rename").strip()

        if has_parent_id:
            endpoint = f"/me/drive/items/{_q(raw_parent_id, field_name='parent_id')}/children"
        elif has_parent_path:
            endpoint = f"/me/drive/root:/{_encode_drive_path(str(raw_parent_path))}:/children"
        else:
            endpoint = "/me/drive/root/children"

        resp = await self._graph_call(
            resolved,
            method="POST",
            path=endpoint,
            json_body={
                "name": name,
                "folder": {},
                "@microsoft.graph.conflictBehavior": conflict,
            },
            missing_bundle="onedrive",
        )
        folder = resp.json()
        return (
            f"{format_account_header(resolved)}\nCreated OneDrive folder "
            f"{folder.get('name', name)!r} (id={folder.get('id', '')}).",
            {"account": resolved.summary.account_id, "folder": folder},
        )

    async def _onedrive_upload_file(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_ONEDRIVE_WRITE, missing_bundle="onedrive"
        )
        source = resolve_upload_source(
            file_path=args.get("file_path") if isinstance(args.get("file_path"), str) else None,
            content=args.get("content") if isinstance(args.get("content"), str) else None,
            name=(
                args.get("name")
                if isinstance(args.get("name"), str)
                else (
                    Path(str(args["remote_path"])).name
                    if isinstance(args.get("remote_path"), str) and args["remote_path"].strip()
                    else None
                )
            ),
            mime_type=None,
            cwd=ctx.cwd,
            confinement_root=ctx.confinement_root,
            max_bytes=MAX_UPLOAD_BYTES,
        )

        raw_parent_id = args.get("parent_id")
        has_parent_id = raw_parent_id is not None and raw_parent_id != ""
        raw_remote_path = args.get("remote_path")
        has_remote_path = raw_remote_path is not None and raw_remote_path != ""
        conflict = str(args.get("conflict_behavior") or "replace").strip()

        if has_parent_id:
            parent_seg = _q(raw_parent_id, field_name="parent_id")
            file_seg = _q(source.filename, field_name="name")
            simple_path = f"/me/drive/items/{parent_seg}:/{file_seg}:/content"
            session_path = f"/me/drive/items/{parent_seg}:/{file_seg}:/createUploadSession"
        else:
            effective_remote = str(raw_remote_path) if has_remote_path else source.filename
            encoded = _encode_drive_path(effective_remote)
            simple_path = f"/me/drive/root:/{encoded}:/content"
            session_path = f"/me/drive/root:/{encoded}:/createUploadSession"

        if source.size <= self._simple_upload_limit_bytes:
            resp = await self._graph_call(
                resolved,
                method="PUT",
                path=simple_path,
                content=source.read_all(),
                headers={"Content-Type": source.mime_type},
                missing_bundle="onedrive",
                timeout_s=UPLOAD_HTTP_TIMEOUT_S,
            )
            uploaded = resp.json()
            mode = "simple"
        else:
            init_resp = await self._graph_call(
                resolved,
                method="POST",
                path=session_path,
                json_body={"item": {"@microsoft.graph.conflictBehavior": conflict}},
                missing_bundle="onedrive",
                timeout_s=UPLOAD_HTTP_TIMEOUT_S,
            )
            upload_url = init_resp.json().get("uploadUrl")
            if not isinstance(upload_url, str) or not upload_url.strip():
                raise PluginApiError(
                    "OneDrive createUploadSession did not return an uploadUrl.",
                    code="upload_failed",
                )
            safe_upload_url = _validate_presigned_url(upload_url, label="OneDrive upload session")
            # Align chunk size to Microsoft Graph's 320 KiB boundary (or exact
            # test override if smaller than 320 KiB in unit tests).
            chunk_size = self._upload_chunk_bytes
            if chunk_size >= ONEDRIVE_CHUNK_MULTIPLE:
                chunk_size = (chunk_size // ONEDRIVE_CHUNK_MULTIPLE) * ONEDRIVE_CHUNK_MULTIPLE

            uploaded: dict[str, Any] = {}
            completed = False
            for start, end, chunk in source.iter_chunks(chunk_size):
                # Do NOT attach Graph Authorization header to pre-authenticated uploadUrl.
                try:
                    chunk_resp = await self._raw_http_request(
                        "PUT",
                        safe_upload_url,
                        content=chunk,
                        headers={
                            "Content-Length": str(len(chunk)),
                            "Content-Range": f"bytes {start}-{end}/{source.size}",
                        },
                        timeout_s=UPLOAD_HTTP_TIMEOUT_S,
                    )
                except httpx.HTTPError as exc:
                    # Never include safe_upload_url or str(exc) — pre-signed URLs carry secrets.
                    raise PluginApiError(
                        f"Network error uploading OneDrive chunk ({type(exc).__name__}).",
                        code="network_error",
                    ) from exc
                if chunk_resp.status_code in (200, 201):
                    try:
                        body_json = chunk_resp.json()
                    except ValueError as exc:
                        raise PluginApiError(
                            "OneDrive upload session returned invalid JSON upon completion.",
                            code="upload_failed",
                            status_code=chunk_resp.status_code,
                        ) from exc
                    if (
                        not isinstance(body_json, dict)
                        or not str(body_json.get("id") or "").strip()
                    ):
                        raise PluginApiError(
                            "OneDrive upload session completed without an item ID.",
                            code="upload_failed",
                            status_code=chunk_resp.status_code,
                        )
                    uploaded = body_json
                    completed = True
                    break
                if chunk_resp.status_code != 202:
                    raise PluginApiError(
                        f"OneDrive chunk upload failed with HTTP {chunk_resp.status_code}.",
                        code="upload_failed",
                        status_code=chunk_resp.status_code,
                    )
            if not completed:
                raise PluginApiError(
                    "OneDrive upload session did not finalize after sending all chunks.",
                    code="upload_failed",
                )
            mode = "upload_session"

        return (
            f"{format_account_header(resolved)}\nUploaded {source.filename!r} "
            f"({format_byte_size(source.size)}, {mode}) to OneDrive "
            f"(id={uploaded.get('id', '')}).",
            {
                "account": resolved.summary.account_id,
                "upload_mode": mode,
                "size": source.size,
                "item": uploaded,
            },
        )

    async def _onedrive_share_item(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args,
            acceptable_scopes=_SCOPES_ONEDRIVE_WRITE,
            missing_bundle="onedrive",
            require_explicit_when_multiple=True,
        )
        item_seg = _q(args.get("item_id"), field_name="item_id")
        item_id = str(args["item_id"]).strip()
        share_type = str(args.get("share_type") or "view").strip()
        scope = str(args.get("scope") or "organization").strip()

        approval_text = (
            f"Share OneDrive item\n"
            f"Account: {sanitize_approval_line(resolved.summary.display_tag)}\n"
            f"Item ID: {sanitize_approval_line(item_id)}\n"
            f"Link type: {sanitize_approval_line(share_type)}\n"
            f"Scope: {sanitize_approval_line(scope)}"
        )
        refusal = await enforce_send_safety_policy(
            MICROSOFT_365_PLUGIN_ID,
            tool_name="onedrive_share_item",
            approval_text=approval_text,
            context=ctx,
            config_root=self._config_root,
        )
        if refusal is not None:
            raise PluginApiError(refusal, code="send_refused")

        resp = await self._graph_call(
            resolved,
            method="POST",
            path=f"/me/drive/items/{item_seg}/createLink",
            json_body={"type": share_type, "scope": scope},
            missing_bundle="onedrive",
        )
        perm = resp.json()
        web_url = (perm.get("link") or {}).get("webUrl", "")
        return (
            f"{format_account_header(resolved)}\nCreated {share_type} ({scope}) sharing link for "
            f"OneDrive item {item_id}: {web_url}",
            {"account": resolved.summary.account_id, "permission": perm},
        )

    async def _sharepoint_list_sites(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_SHAREPOINT_READ, missing_bundle="sharepoint"
        )
        search = str(args.get("search") or "*").strip() or "*"
        max_results = max(1, min(int(args.get("max_results") or 25), 100))

        resp = await self._graph_call(
            resolved,
            method="GET",
            path="/sites",
            params={"search": search, "$top": max_results},
            missing_bundle="sharepoint",
        )
        sites = resp.json().get("value") or []
        header = format_account_header(resolved)
        if not sites:
            return (
                f"{header}\nNo SharePoint sites matched {search!r}.",
                {"account": resolved.summary.account_id, "sites": []},
            )

        lines = [header, f"SharePoint sites ({len(sites)}):"]
        for site in sites:
            lines.append(
                f"- [{site.get('id', '')}] {site.get('displayName') or site.get('name', '')} | "
                f"{site.get('webUrl', '')}"
            )
        return "\n".join(lines), {"account": resolved.summary.account_id, "sites": sites}

    async def _sharepoint_search(
        self, args: dict[str, Any], _ctx: ToolContext
    ) -> tuple[str, dict[str, Any]]:
        resolved = self._resolve_and_check_scope(
            args, acceptable_scopes=_SCOPES_SHAREPOINT_READ, missing_bundle="sharepoint"
        )
        query = str(args.get("query") or "").strip()
        if not query:
            raise PluginApiError("`query` is required.", code="invalid_args")
        raw_site_id = args.get("site_id")
        has_site_id = raw_site_id is not None and raw_site_id != ""
        max_results = max(1, min(int(args.get("max_results") or 25), 100))
        header = format_account_header(resolved)

        if has_site_id:
            site_seg = _q(raw_site_id, field_name="site_id")
            site_id = str(raw_site_id).strip()
            escaped = _escape_odata_search(query)
            resp = await self._graph_call(
                resolved,
                method="GET",
                path=f"/sites/{site_seg}/drive/root/search(q='{escaped}')",
                params={"$top": max_results},
                missing_bundle="sharepoint",
            )
            items = resp.json().get("value") or []
            if not items:
                return f"{header}\nNo SharePoint items matched {query!r} in site {site_id}.", {
                    "account": resolved.summary.account_id,
                    "items": [],
                }
            lines = [header, f"Found {len(items)} SharePoint item(s) in site {site_id}:"]
            for item in items:
                lines.append(
                    f"- [{item.get('id', '')}] {item.get('name', '')} | {item.get('webUrl', '')}"
                )
            return "\n".join(lines), {"account": resolved.summary.account_id, "items": items}

        resp = await self._graph_call(
            resolved,
            method="POST",
            path="/search/query",
            json_body={
                "requests": [
                    {
                        "entityTypes": ["driveItem", "listItem", "site"],
                        "query": {"queryString": query},
                        "size": max_results,
                    }
                ]
            },
            missing_bundle="sharepoint",
        )
        body = resp.json()
        hits: list[dict[str, Any]] = []
        for batch in body.get("value") or []:
            for container in batch.get("hitsContainers") or []:
                for hit in container.get("hits") or []:
                    if isinstance(hit, dict):
                        hits.append(hit)
        if not hits:
            return (
                f"{header}\nNo SharePoint results matched {query!r}.",
                {"account": resolved.summary.account_id, "hits": []},
            )

        lines = [header, f"Found {len(hits)} SharePoint result(s):"]
        for hit in hits:
            raw_res = hit.get("resource")
            res: dict[str, Any] = raw_res if isinstance(raw_res, dict) else {}
            title = res.get("name") or res.get("displayName") or hit.get("hitId", "")
            url = res.get("webUrl", "")
            summary = truncate_preview(str(hit.get("summary") or ""), 140)
            lines.append(f"- {title} | {url}\n  {summary}")
        return "\n".join(lines), {"account": resolved.summary.account_id, "hits": hits}

    # ------------------------------------------------------------------
    # Approval description helpers
    # ------------------------------------------------------------------

    def _describe_calendar_write(self, action: str, args: dict[str, Any], _cwd: str) -> str:
        acct = self._account_tag(args)
        attendees = normalize_recipients(args.get("attendees"))
        lines = [
            sanitize_approval_line(action),
            f"Account: {sanitize_approval_line(acct)}",
            f"Calendar: {sanitize_approval_line(args.get('calendar_id') or 'default')}",
        ]
        if args.get("event_id"):
            lines.append(f"Event ID: {sanitize_approval_line(args['event_id'])}")
        if args.get("subject"):
            lines.append(f"Subject: {sanitize_approval_line(args['subject'])}")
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
        if args.get("body"):
            lines.append(f"Preview: {truncate_preview(str(args['body']))}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Tool specs & VirtualMcpServer interface
    # ------------------------------------------------------------------

    def _tool_specs(self) -> list[dict[str, Any]]:
        acct_prop: dict[str, Any] = {
            "type": "string",
            "description": (
                "Optional Microsoft 365 account selector (label, email, domain, or account_id). "
                "Required for send/share/delete when >=2 accounts are connected."
            ),
        }

        return [
            {
                "name": "list_accounts",
                "description": (
                    "List all connected Microsoft 365 accounts (Personal MSA and "
                    "Work/School Entra), labels, default flag, bundles, and status."
                ),
                "parameters": {"type": "object", "properties": {}},
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._list_accounts,
            },
            # Outlook Mail
            {
                "name": "mail_search",
                "description": "Search or list Outlook messages via Microsoft Graph.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "folder_id": {"type": "string"},
                        "max_results": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 50,
                            "default": 10,
                        },
                        "account": acct_prop,
                    },
                },
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._mail_search,
            },
            {
                "name": "mail_get_message",
                "description": "Get full headers and text body of an Outlook email message.",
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
                "handler": self._mail_get_message,
            },
            {
                "name": "mail_list_folders",
                "description": "List Outlook mail folders and unread counts.",
                "parameters": {"type": "object", "properties": {"account": acct_prop}},
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._mail_list_folders,
            },
            {
                "name": "mail_create_draft",
                "description": "Create an Outlook draft email without sending it.",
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
                        "account": acct_prop,
                    },
                },
                "approval_tier": "write",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": False},
                "describe_approval": lambda args, _cwd: describe_email_approval(
                    action="Create Outlook draft",
                    from_account=self._account_tag(args),
                    to=normalize_recipients(args.get("to")),
                    cc=normalize_recipients(args.get("cc")),
                    bcc=normalize_recipients(args.get("bcc")),
                    subject=str(args.get("subject") or ""),
                    body=str(args.get("body") or ""),
                ),
                "handler": self._mail_create_draft,
            },
            {
                "name": "mail_update_draft",
                "description": "Update an existing Outlook draft message.",
                "parameters": {
                    "type": "object",
                    "required": ["message_id"],
                    "properties": {
                        "message_id": {"type": "string"},
                        "to": {
                            "oneOf": [
                                {"type": "string"},
                                {"type": "array", "items": {"type": "string"}},
                            ]
                        },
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
                        "subject": {"type": "string"},
                        "body": {"type": "string"},
                        "html": {"type": "boolean", "default": False},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "write",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": False},
                "describe_approval": lambda args, _cwd: describe_email_approval(
                    action="Update Outlook draft",
                    from_account=self._account_tag(args),
                    to=normalize_recipients(args.get("to")),
                    cc=normalize_recipients(args.get("cc")),
                    subject=str(args["subject"]) if args.get("subject") is not None else None,
                    body=str(args["body"]) if args.get("body") is not None else None,
                    extra_lines=(f"Draft message ID: {args.get('message_id', '?')}",),
                ),
                "handler": self._mail_update_draft,
            },
            {
                "name": "mail_move_message",
                "description": "Move an Outlook email to another mail folder.",
                "parameters": {
                    "type": "object",
                    "required": ["message_id", "destination_folder_id"],
                    "properties": {
                        "message_id": {"type": "string"},
                        "destination_folder_id": {"type": "string"},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "write",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": False},
                "describe_approval": lambda args, _cwd: (
                    f"Move Outlook email\n"
                    f"Account: {sanitize_approval_line(self._account_tag(args))}\n"
                    f"Message ID: {sanitize_approval_line(args.get('message_id', '?'))}\n"
                    f"Destination folder: "
                    f"{sanitize_approval_line(args.get('destination_folder_id', '?'))}"
                ),
                "handler": self._mail_move_message,
            },
            {
                "name": "mail_send_message",
                "description": (
                    "Send an Outlook email immediately. "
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
                        "attachments": {"type": "array", "items": {"type": "string"}},
                        "save_to_sent_items": {"type": "boolean", "default": True},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "exec",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": True},
                "describe_approval": lambda args, _cwd: describe_email_approval(
                    action="Send Outlook email",
                    from_account=self._account_tag(args),
                    to=normalize_recipients(args.get("to")),
                    cc=normalize_recipients(args.get("cc")),
                    bcc=normalize_recipients(args.get("bcc")),
                    subject=str(args.get("subject") or ""),
                    attachments=args.get("attachments") or (),
                    body=str(args.get("body") or ""),
                ),
                "handler": self._mail_send_message,
            },
            {
                "name": "mail_send_draft",
                "description": (
                    "Send an existing Outlook draft message by ID. "
                    "Requires explicit `account` when >=2 accounts are connected."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["message_id"],
                    "properties": {"message_id": {"type": "string"}, "account": acct_prop},
                },
                "approval_tier": "exec",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": True},
                "describe_approval": lambda args, _cwd: describe_email_approval(
                    action="Send Outlook draft",
                    from_account=self._account_tag(args),
                    extra_lines=(f"Draft message ID: {args.get('message_id', '?')}",),
                ),
                "handler": self._mail_send_draft,
            },
            {
                "name": "mail_reply_message",
                "description": (
                    "Reply (or reply-all) to an Outlook email message. "
                    "Requires explicit `account` when >=2 accounts are connected."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["message_id", "comment"],
                    "properties": {
                        "message_id": {"type": "string"},
                        "comment": {"type": "string"},
                        "reply_all": {"type": "boolean", "default": False},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "exec",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": True},
                "describe_approval": lambda args, _cwd: describe_email_approval(
                    action=(
                        "Reply all to Outlook email"
                        if args.get("reply_all")
                        else "Reply to Outlook email"
                    ),
                    from_account=self._account_tag(args),
                    body=str(args.get("comment") or ""),
                    extra_lines=(f"Message ID: {args.get('message_id', '?')}",),
                ),
                "handler": self._mail_reply_message,
            },
            # Outlook Calendar
            {
                "name": "calendar_list_calendars",
                "description": "List Outlook calendars for a connected Microsoft 365 account.",
                "parameters": {"type": "object", "properties": {"account": acct_prop}},
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._calendar_list_calendars,
            },
            {
                "name": "calendar_list_events",
                "description": (
                    "List Outlook calendar events "
                    "(uses /calendarView when start_datetime and end_datetime are provided)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "calendar_id": {"type": "string"},
                        "start_datetime": {
                            "type": "string",
                            "description": "ISO 8601 window start.",
                        },
                        "end_datetime": {"type": "string", "description": "ISO 8601 window end."},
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
                "handler": self._calendar_list_events,
            },
            {
                "name": "calendar_get_event",
                "description": "Get details of a single Outlook calendar event.",
                "parameters": {
                    "type": "object",
                    "required": ["event_id"],
                    "properties": {
                        "event_id": {"type": "string"},
                        "calendar_id": {"type": "string"},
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
                    "Create an Outlook calendar event "
                    "(escalates to exec approval when attendees are invited)."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["subject", "start", "end"],
                    "properties": {
                        "subject": {"type": "string"},
                        "start": {"type": "string"},
                        "end": {"type": "string"},
                        "timezone": {"type": "string", "default": "UTC"},
                        "calendar_id": {"type": "string"},
                        "body": {"type": "string"},
                        "location": {"type": "string"},
                        "is_all_day": {"type": "boolean", "default": False},
                        "attendees": {"type": "array", "items": {"type": "string"}},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "write",
                "call_approval_tier": _calendar_approval_tier,
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": False},
                "describe_approval": lambda args, cwd: self._describe_calendar_write(
                    "Create Outlook calendar event", args, cwd
                ),
                "handler": self._calendar_create_event,
            },
            {
                "name": "calendar_update_event",
                "description": (
                    "Update an Outlook calendar event "
                    "(escalates to exec approval when attendees are set)."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["event_id"],
                    "properties": {
                        "event_id": {"type": "string"},
                        "calendar_id": {"type": "string"},
                        "subject": {"type": "string"},
                        "start": {"type": "string"},
                        "end": {"type": "string"},
                        "timezone": {"type": "string", "default": "UTC"},
                        "body": {"type": "string"},
                        "location": {"type": "string"},
                        "attendees": {"type": "array", "items": {"type": "string"}},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "write",
                "call_approval_tier": _calendar_approval_tier,
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": False},
                "describe_approval": lambda args, cwd: self._describe_calendar_write(
                    "Update Outlook calendar event", args, cwd
                ),
                "handler": self._calendar_update_event,
            },
            {
                "name": "calendar_delete_event",
                "description": (
                    "Delete an Outlook calendar event. "
                    "Requires explicit `account` when >=2 accounts are connected."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["event_id"],
                    "properties": {
                        "event_id": {"type": "string"},
                        "calendar_id": {"type": "string"},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "exec",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": True},
                "describe_approval": lambda args, _cwd: (
                    f"Delete Outlook calendar event\n"
                    f"Account: {sanitize_approval_line(self._account_tag(args))}\n"
                    f"Calendar: {sanitize_approval_line(args.get('calendar_id') or 'default')}\n"
                    f"Event ID: {sanitize_approval_line(args.get('event_id', '?'))}"
                ),
                "handler": self._calendar_delete_event,
            },
            # OneDrive & SharePoint
            {
                "name": "onedrive_search",
                "description": "Search files and folders in OneDrive.",
                "parameters": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": {"type": "string"},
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
                "handler": self._onedrive_search,
            },
            {
                "name": "onedrive_list_children",
                "description": "List files and subfolders in OneDrive root or a specific folder.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "item_id": {"type": "string"},
                        "path": {"type": "string"},
                        "max_results": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 200,
                            "default": 50,
                        },
                        "account": acct_prop,
                    },
                },
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._onedrive_list_children,
            },
            {
                "name": "onedrive_get_item",
                "description": "Get metadata for a OneDrive file or folder by ID or path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "item_id": {"type": "string"},
                        "path": {"type": "string"},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._onedrive_get_item,
            },
            {
                "name": "onedrive_read_file",
                "description": "Download and read text content of a OneDrive file (with size cap).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "item_id": {"type": "string"},
                        "path": {"type": "string"},
                        "max_bytes": {"type": "integer", "default": 200000},
                        "account": acct_prop,
                    },
                },
                "approval_tier": "read",
                "interruptible": True,
                "mcp_annotations": {"readOnlyHint": True, "destructiveHint": False},
                "handler": self._onedrive_read_file,
            },
            {
                "name": "onedrive_create_folder",
                "description": "Create a new folder in OneDrive.",
                "parameters": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": {"type": "string"},
                        "parent_id": {"type": "string"},
                        "parent_path": {"type": "string"},
                        "conflict_behavior": {
                            "type": "string",
                            "enum": ["rename", "fail", "replace"],
                            "default": "rename",
                        },
                        "account": acct_prop,
                    },
                },
                "approval_tier": "write",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": False},
                "describe_approval": lambda args, _cwd: (
                    "Create OneDrive folder\n"
                    f"Account: {sanitize_approval_line(self._account_tag(args))}\n"
                    f"Folder name: {sanitize_approval_line(args.get('name', '?'))}\n"
                    "Parent: "
                    + sanitize_approval_line(
                        args.get("parent_path") or args.get("parent_id") or "root"
                    )
                ),
                "handler": self._onedrive_create_folder,
            },
            {
                "name": "onedrive_upload_file",
                "description": (
                    "Upload a local file (up to 100 MiB, simple PUT or createUploadSession "
                    "chunked) or inline text to OneDrive."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "content": {"type": "string"},
                        "remote_path": {
                            "type": "string",
                            "description": (
                                "Target path under OneDrive root (e.g. 'Reports/q4.pdf')."
                            ),
                        },
                        "name": {
                            "type": "string",
                            "description": "Target filename (when using parent_id or root).",
                        },
                        "parent_id": {"type": "string"},
                        "conflict_behavior": {
                            "type": "string",
                            "enum": ["rename", "fail", "replace"],
                            "default": "replace",
                        },
                        "account": acct_prop,
                    },
                },
                "approval_tier": "write",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": False},
                "describe_approval": lambda args, cwd: describe_upload_approval(
                    service="OneDrive",
                    account_tag=self._account_tag(args),
                    file_path=(
                        args.get("file_path") if isinstance(args.get("file_path"), str) else None
                    ),
                    content=args.get("content") if isinstance(args.get("content"), str) else None,
                    target_name=(
                        args.get("name")
                        if isinstance(args.get("name"), str)
                        else (
                            Path(str(args["remote_path"])).name
                            if isinstance(args.get("remote_path"), str)
                            and args["remote_path"].strip()
                            else None
                        )
                    ),
                    target_folder=(
                        str(Path(str(args["remote_path"])).parent)
                        if isinstance(args.get("remote_path"), str) and "/" in args["remote_path"]
                        else (
                            args.get("parent_id")
                            if isinstance(args.get("parent_id"), str)
                            else "root"
                        )
                    ),
                    cwd=cwd,
                ),
                "handler": self._onedrive_upload_file,
            },
            {
                "name": "onedrive_share_item",
                "description": (
                    "Create a sharing link for a OneDrive item. "
                    "Requires explicit `account` when >=2 accounts are connected."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["item_id"],
                    "properties": {
                        "item_id": {"type": "string"},
                        "share_type": {
                            "type": "string",
                            "enum": ["view", "edit", "embed"],
                            "default": "view",
                        },
                        "scope": {
                            "type": "string",
                            "enum": ["organization", "anonymous", "users"],
                            "default": "organization",
                        },
                        "account": acct_prop,
                    },
                },
                "approval_tier": "exec",
                "interruptible": False,
                "mcp_annotations": {"readOnlyHint": False, "destructiveHint": True},
                "describe_approval": lambda args, _cwd: (
                    f"Share OneDrive item\n"
                    f"Account: {sanitize_approval_line(self._account_tag(args))}\n"
                    f"Item ID: {sanitize_approval_line(args.get('item_id', '?'))}\n"
                    f"Link type: {sanitize_approval_line(args.get('share_type') or 'view')} | "
                    f"Scope: {sanitize_approval_line(args.get('scope') or 'organization')}"
                ),
                "handler": self._onedrive_share_item,
            },
            {
                "name": "sharepoint_list_sites",
                "description": (
                    "List accessible SharePoint sites "
                    "(requires opt-in 'sharepoint' scope bundle)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "search": {"type": "string", "default": "*"},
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
                "handler": self._sharepoint_list_sites,
            },
            {
                "name": "sharepoint_search",
                "description": (
                    "Search documents and items across SharePoint "
                    "(requires opt-in 'sharepoint' scope bundle)."
                ),
                "parameters": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": {"type": "string"},
                        "site_id": {"type": "string"},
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
                "handler": self._sharepoint_search,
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
                            f"Microsoft 365 {tool_name} failed: {exc}",
                            details={"code": "unexpected_error"},
                        )

                return _execute

            tools.append(
                AgentTool(
                    name=raw_name,
                    label=f"Microsoft 365: {raw_name}",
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
    "GRAPH_API_BASE",
    "Microsoft365VirtualServer",
    "ONEDRIVE_CHUNK_MULTIPLE",
    "ONEDRIVE_SIMPLE_UPLOAD_LIMIT",
    "ONEDRIVE_UPLOAD_CHUNK_BYTES",
]
