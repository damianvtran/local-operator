"""Unit tests for the built-in Google Workspace native VirtualMcpServer plugin."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.harness.types import ToolContext
from local_operator.plugins.accounts import (
    GOOGLE_WORKSPACE_AUTH_PROVIDER,
    upsert_plugin_account,
)
from local_operator.plugins.google_workspace import GoogleWorkspaceVirtualServer
from local_operator.plugins.store import PluginStore
from local_operator.providers.auth_store import AuthStore


def _seed_google_accounts(
    tmp_path: Path,
    store: AuthStore,
    *,
    work_scopes: list[str] | None = None,
    personal_scopes: list[str] | None = None,
) -> None:
    future = int(time.time() * 1000) + 3_600_000
    full_scopes = [
        "openid",
        "email",
        "profile",
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.compose",
        "https://www.googleapis.com/auth/gmail.send",
        "https://www.googleapis.com/auth/gmail.modify",
        "https://www.googleapis.com/auth/calendar.readonly",
        "https://www.googleapis.com/auth/calendar.events",
        "https://www.googleapis.com/auth/drive.readonly",
        "https://www.googleapis.com/auth/drive.file",
    ]
    upsert_plugin_account(
        GOOGLE_WORKSPACE_AUTH_PROVIDER,
        {
            "account_id": "sub-work",
            "email": "alice@acme.com",
            "display_name": "Alice Acme",
            "domain": "acme.com",
            "account_type": "workspace",
            "bundles": ["gmail_read_draft", "gmail_send", "calendar", "drive"],
            "scopes": work_scopes if work_scopes is not None else full_scopes,
            "access": "tok-google-work",
            "refresh": "rt-google-work",
            "expires": future,
            "client_mode": "broker",
        },
        label="Work",
        make_default=True,
        config_root=tmp_path,
        auth_store=store,
    )
    upsert_plugin_account(
        GOOGLE_WORKSPACE_AUTH_PROVIDER,
        {
            "account_id": "sub-personal",
            "email": "alice.home@gmail.com",
            "display_name": "Alice Home",
            "domain": "gmail.com",
            "account_type": "personal",
            "bundles": ["gmail_read_draft", "calendar", "drive"],
            "scopes": (
                personal_scopes
                if personal_scopes is not None
                else [
                    "openid",
                    "email",
                    "https://www.googleapis.com/auth/gmail.readonly",
                    "https://www.googleapis.com/auth/gmail.compose",
                    "https://www.googleapis.com/auth/calendar.readonly",
                    "https://www.googleapis.com/auth/calendar.events",
                    "https://www.googleapis.com/auth/drive.readonly",
                    "https://www.googleapis.com/auth/drive.file",
                ]
            ),
            "access": "tok-google-personal",
            "refresh": "rt-google-personal",
            "expires": future,
            "client_mode": "broker",
        },
        label="Personal",
        config_root=tmp_path,
        auth_store=store,
    )


def _tool_map(server: GoogleWorkspaceVirtualServer) -> dict[str, Any]:
    return {t.name: t for t in server.build_tools()}


@pytest.mark.asyncio
async def test_google_parallel_multi_account_reads_and_disambiguation(tmp_path: Path) -> None:
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    _seed_google_accounts(tmp_path, store)

    seen_auth_headers: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        seen_auth_headers.append(auth)
        url = str(request.url)
        if "/gmail/v1/users/me/messages?" in url or url.endswith("/gmail/v1/users/me/messages"):
            mid = "msg-work-1" if auth == "Bearer tok-google-work" else "msg-personal-1"
            return httpx.Response(200, json={"messages": [{"id": mid, "threadId": f"th-{mid}"}]})
        if "/gmail/v1/users/me/messages/msg-work-1" in url:
            return httpx.Response(
                200,
                json={
                    "id": "msg-work-1",
                    "threadId": "th-work",
                    "snippet": "Q4 board deck",
                    "payload": {
                        "headers": [
                            {"name": "Subject", "value": "Board Deck"},
                            {"name": "From", "value": "ceo@acme.com"},
                            {"name": "Date", "value": "Mon, 1 Dec 2026"},
                        ]
                    },
                },
            )
        if "/gmail/v1/users/me/messages/msg-personal-1" in url:
            return httpx.Response(
                200,
                json={
                    "id": "msg-personal-1",
                    "threadId": "th-personal",
                    "snippet": "Flight itinerary",
                    "payload": {
                        "headers": [
                            {"name": "Subject", "value": "Flight Confirmation"},
                            {"name": "From", "value": "airlines@example.com"},
                            {"name": "Date", "value": "Mon, 1 Dec 2026"},
                        ]
                    },
                },
            )
        return httpx.Response(404)

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
            server = GoogleWorkspaceVirtualServer(
                config_root=tmp_path, auth_store=store, http_client=http
            )
            assert server.status() == "connected"
            tools = _tool_map(server)
            ctx = ToolContext(cwd=str(tmp_path))

            # list_accounts exposes both accounts with zero tokens
            acct_res = await tools["list_accounts"].execute("c0", {}, None, None, ctx)
            assert acct_res.is_error is False
            acct_text = acct_res.content[0].text
            assert "Work <alice@acme.com>" in acct_text
            assert "Personal <alice.home@gmail.com>" in acct_text
            assert "tok-google-" not in acct_text

            # Parallel search across both accounts simultaneously
            res_work, res_personal = await asyncio.gather(
                tools["gmail_search"].execute(
                    "c1", {"query": "deck", "account": "Work"}, None, None, ctx
                ),
                tools["gmail_search"].execute(
                    "c2", {"query": "flight", "account": "Personal"}, None, None, ctx
                ),
            )
            assert res_work.is_error is False
            assert res_personal.is_error is False
            assert "Board Deck" in res_work.content[0].text
            assert "Flight Confirmation" in res_personal.content[0].text
            assert "Bearer tok-google-work" in seen_auth_headers
            assert "Bearer tok-google-personal" in seen_auth_headers

            # Read with omitted account uses default (Work) AND announces sibling account
            res_default = await tools["gmail_search"].execute(
                "c3", {"query": "deck"}, None, None, ctx
            )
            assert res_default.is_error is False
            assert (
                "Account: Work <alice@acme.com> (other accounts: Personal <alice.home@gmail.com>)"
                in res_default.content[0].text
            )

            # Send/share/delete/external-invite refuse omitted `account` when >=2 connected
            for tool_name, args in (
                ("gmail_send_message", {"to": "bob@example.com", "subject": "Hi", "body": "Hello"}),
                ("gmail_send_draft", {"draft_id": "d1"}),
                ("calendar_delete_event", {"event_id": "ev1"}),
                ("drive_share_file", {"file_id": "f1", "email_address": "bob@example.com"}),
                (
                    "calendar_create_event",
                    {
                        "summary": "Sync",
                        "start": "2026-12-10T10:00:00Z",
                        "end": "2026-12-10T11:00:00Z",
                        "attendees": ["bob@example.com"],
                    },
                ),
            ):
                refusal = await tools[tool_name].execute("ref", args, None, None, ctx)
                assert refusal.is_error is True, f"{tool_name} should refuse omitted account"
                assert refusal.details is not None
                assert refusal.details["code"] == "explicit_account_required"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_google_gmail_calendar_drive_uploads_and_approvals(tmp_path: Path) -> None:
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    _seed_google_accounts(tmp_path, store)

    resumable_chunks: list[tuple[str, bytes]] = []
    sent_payloads: list[dict[str, Any]] = []
    encoded_plain = base64.urlsafe_b64encode(b"Hello from MIME body!").decode("ascii")

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        method = request.method
        if method == "GET" and "/gmail/v1/users/me/messages/m1" in url:
            return httpx.Response(
                200,
                json={
                    "id": "m1",
                    "threadId": "t1",
                    "labelIds": ["INBOX"],
                    "payload": {
                        "headers": [
                            {"name": "From", "value": "sender@acme.com"},
                            {"name": "To", "value": "alice@acme.com"},
                            {"name": "Subject", "value": "Project Alpha"},
                        ],
                        "parts": [
                            {"mimeType": "text/plain", "body": {"data": encoded_plain}},
                            {
                                "filename": "spec.pdf",
                                "mimeType": "application/pdf",
                                "body": {"size": 2048},
                            },
                        ],
                    },
                },
            )
        if method == "POST" and url.endswith("/gmail/v1/users/me/drafts"):
            sent_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"id": "draft-123"})
        if method == "POST" and url.endswith("/gmail/v1/users/me/messages/send"):
            sent_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"id": "sent-456", "threadId": "th-456"})
        if method == "POST" and "/calendar/v3/calendars/primary/events" in url:
            body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json={"id": "ev-99", "summary": body["summary"]})
        if method == "GET" and "/drive/v3/files/doc-1/export" in url:
            assert request.url.params.get("mimeType") == "text/plain"
            return httpx.Response(200, content=b"Exported Google Doc text")
        if method == "GET" and "/drive/v3/files/doc-1" in url:
            return httpx.Response(
                200,
                json={
                    "id": "doc-1",
                    "name": "Architecture Doc",
                    "mimeType": "application/vnd.google-apps.document",
                },
            )
        if method == "GET" and "/drive/v3/files/sheet-1/export" in url:
            assert request.url.params.get("mimeType") == "text/csv"
            return httpx.Response(200, content=b"col1,col2\n1,2\n")
        if method == "GET" and "/drive/v3/files/sheet-1" in url:
            return httpx.Response(
                200,
                json={
                    "id": "sheet-1",
                    "name": "Budget",
                    "mimeType": "application/vnd.google-apps.spreadsheet",
                },
            )
        if method == "POST" and "/upload/drive/v3/files" in url and "uploadType=multipart" in url:
            return httpx.Response(200, json={"id": "drive-small-1", "name": "small.txt"})
        if method == "POST" and "/upload/drive/v3/files" in url and "uploadType=resumable" in url:
            return httpx.Response(
                200,
                headers={"Location": "https://www.googleapis.com/upload/drive/v3/session/xyz"},
            )
        if method == "PUT" and url == "https://www.googleapis.com/upload/drive/v3/session/xyz":
            cr = request.headers.get("Content-Range", "")
            resumable_chunks.append((cr, request.content))
            # Return 308 for first chunk, 200 for final chunk
            if len(resumable_chunks) == 1:
                return httpx.Response(308)
            return httpx.Response(200, json={"id": "drive-large-2", "name": "large.bin"})
        return httpx.Response(404, json={"error": {"message": f"unhandled {method} {url}"}})

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
            # Lower resumable threshold to 300 KiB so we test real multi-chunk 308 -> 200
            server = GoogleWorkspaceVirtualServer(
                config_root=tmp_path,
                auth_store=store,
                http_client=http,
                resumable_threshold_bytes=300 * 1024,
                resumable_chunk_bytes=256 * 1024,
            )
            tools = _tool_map(server)
            ctx = ToolContext(cwd=str(tmp_path))

            # Approval metadata checks (Decision A3)
            assert tools["gmail_search"].approval_tier == "read"
            assert tools["gmail_search"].interruptible is True
            assert tools["gmail_search"].mcp_annotations == {
                "readOnlyHint": True,
                "destructiveHint": False,
            }

            assert tools["gmail_create_draft"].approval_tier == "write"
            assert tools["gmail_send_message"].approval_tier == "exec"
            assert tools["gmail_send_message"].mcp_annotations["destructiveHint"] is True

            # Rich describe_approval for send shows From, To, CC, Subject, attachments, preview
            send_desc = tools["gmail_send_message"].describe_approval(
                {
                    "account": "Work",
                    "to": ["bob@example.com"],
                    "cc": ["carol@example.com"],
                    "subject": "Quarterly Update",
                    "attachments": ["/tmp/report.pdf"],
                    "body": "A" * 300,
                },
                str(tmp_path),
            )
            assert "From: Work <alice@acme.com>" in send_desc
            assert "To: bob@example.com" in send_desc
            assert "CC: carol@example.com" in send_desc
            assert "Subject: Quarterly Update" in send_desc
            assert "report.pdf" in send_desc
            assert "..." in send_desc

            # Calendar call_approval_tier: solo -> write, with attendees -> exec
            cal_tool = tools["calendar_create_event"]
            assert cal_tool.approval_tier == "write"
            assert cal_tool.call_approval_tier({"summary": "Focus block"}) == "write"
            assert (
                cal_tool.call_approval_tier({"summary": "1:1", "attendees": ["bob@example.com"]})
                == "exec"
            )

            # Gmail get message decodes MIME + attachments
            msg_res = await tools["gmail_get_message"].execute(
                "m1", {"message_id": "m1", "account": "Work"}, None, None, ctx
            )
            assert msg_res.is_error is False
            assert "Hello from MIME body!" in msg_res.content[0].text
            assert "spec.pdf" in msg_res.content[0].text

            # Gmail draft & send (default Decision A3 allows send directly on tool exec)
            draft_res = await tools["gmail_create_draft"].execute(
                "d1",
                {
                    "to": "bob@example.com",
                    "subject": "Draft Subj",
                    "body": "Body",
                    "account": "Work",
                },
                None,
                None,
                ctx,
            )
            assert draft_res.is_error is False
            assert "draft-123" in draft_res.content[0].text

            send_res = await tools["gmail_send_message"].execute(
                "s1",
                {
                    "to": "bob@example.com",
                    "subject": "Live Subj",
                    "body": "Hello!",
                    "account": "Work",
                },
                None,
                None,
                ctx,
            )
            assert send_res.is_error is False
            assert "sent-456" in send_res.content[0].text

            # Missing scope error on Personal account (no gmail.send scope!)
            missing_scope_res = await tools["gmail_send_message"].execute(
                "s2",
                {"to": "bob@example.com", "subject": "Fail", "body": "Hi", "account": "Personal"},
                None,
                None,
                ctx,
            )
            assert missing_scope_res.is_error is True
            assert missing_scope_res.details["code"] == "missing_scope"
            assert "gmail_send" in missing_scope_res.content[0].text

            # Opt-in confirm_before_send=True enforces interactive gate; declined -> refused
            PluginStore(tmp_path).update_settings(
                "google-workspace", confirm_before_send=True, allow_unattended_send=False
            )
            unattended_ctx = ToolContext(cwd=str(tmp_path), job_id="bg-job-1")
            refused_bg = await tools["gmail_send_message"].execute(
                "s3",
                {"to": "bob@example.com", "subject": "BG", "body": "Hi", "account": "Work"},
                None,
                None,
                unattended_ctx,
            )
            assert refused_bg.is_error is True
            assert "allow_unattended_send=false" in refused_bg.content[0].text

            # Drive read exports Google Docs & Sheets
            doc_res = await tools["drive_read_file"].execute(
                "dr1", {"file_id": "doc-1", "account": "Work"}, None, None, ctx
            )
            assert doc_res.is_error is False
            assert "Exported Google Doc text" in doc_res.content[0].text

            sheet_res = await tools["drive_read_file"].execute(
                "dr2", {"file_id": "sheet-1", "account": "Work"}, None, None, ctx
            )
            assert sheet_res.is_error is False
            assert "col1,col2" in sheet_res.content[0].text

            # Drive upload: small multipart + large resumable chunked + directory validation
            small_file = tmp_path / "small.txt"
            small_file.write_text("hello drive", encoding="utf-8")
            up_desc = tools["drive_upload_file"].describe_approval(
                {"file_path": str(small_file), "parent_id": "folder-9", "account": "Work"},
                str(tmp_path),
            )
            assert "Work <alice@acme.com>" in up_desc
            assert "small.txt" in up_desc
            assert "11 B" in up_desc
            assert "folder-9" in up_desc

            up_small = await tools["drive_upload_file"].execute(
                "u1", {"file_path": str(small_file), "account": "Work"}, None, None, ctx
            )
            assert up_small.is_error is False
            assert up_small.details["upload_mode"] == "multipart"

            large_file = tmp_path / "large.bin"
            large_file.write_bytes(b"X" * (400 * 1024))
            up_large = await tools["drive_upload_file"].execute(
                "u2", {"file_path": str(large_file), "account": "Work"}, None, None, ctx
            )
            assert up_large.is_error is False
            assert up_large.details["upload_mode"] == "resumable"
            assert len(resumable_chunks) == 2
            assert resumable_chunks[0][0] == f"bytes 0-{256 * 1024 - 1}/{400 * 1024}"
            assert resumable_chunks[1][0] == f"bytes {256 * 1024}-{400 * 1024 - 1}/{400 * 1024}"

            # Directory path rejected cleanly
            dir_err = await tools["drive_upload_file"].execute(
                "u3", {"file_path": str(tmp_path), "account": "Work"}, None, None, ctx
            )
            assert dir_err.is_error is True
            assert "directory" in dir_err.content[0].text.lower()
    finally:
        store.close()


@pytest.mark.asyncio
async def test_google_401_triggers_single_refresh_retry(tmp_path: Path) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    refresh_calls = 0

    class _BrokerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            nonlocal refresh_calls
            refresh_calls += 1
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {
                    "access_token": "tok-google-refreshed-401",
                    "expires_in": 3600,
                    "token_type": "Bearer",
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    broker = ThreadingHTTPServer(("127.0.0.1", 0), _BrokerHandler)
    port = broker.server_address[1]
    thread = threading.Thread(target=broker.serve_forever, daemon=True)
    thread.start()

    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        upsert_plugin_account(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "account_id": "sub-401",
                "email": "retry@acme.com",
                "account_type": "workspace",
                "bundles": ["gmail_read_draft"],
                "scopes": ["openid", "email", "https://www.googleapis.com/auth/gmail.readonly"],
                "access": "tok-google-stale-401",
                "refresh": "rt-google-401",
                "expires": int(time.time() * 1000) + 3_600_000,
                "client_mode": "broker",
                "client_id": "broker-cid.apps.googleusercontent.com",
                "broker_url": f"http://127.0.0.1:{port}",
            },
            label="Work",
            config_root=tmp_path,
            auth_store=store,
        )

        api_attempts: list[str] = []

        def _api_handler(request: httpx.Request) -> httpx.Response:
            auth = request.headers.get("Authorization", "")
            api_attempts.append(auth)
            if auth == "Bearer tok-google-stale-401":
                return httpx.Response(401, json={"error": {"message": "Invalid Credentials"}})
            if auth == "Bearer tok-google-refreshed-401":
                return httpx.Response(
                    200, json={"labels": [{"id": "INBOX", "name": "INBOX", "type": "system"}]}
                )
            return httpx.Response(500)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_api_handler)) as http:
            server = GoogleWorkspaceVirtualServer(
                config_root=tmp_path, auth_store=store, http_client=http
            )
            tools = _tool_map(server)
            res = await tools["gmail_list_labels"].execute(
                "lbl1", {}, None, None, ToolContext(cwd=str(tmp_path))
            )
            assert res.is_error is False
            assert "INBOX" in res.content[0].text
            assert refresh_calls == 1
            assert api_attempts == [
                "Bearer tok-google-stale-401",
                "Bearer tok-google-refreshed-401",
            ]
    finally:
        store.close()
        broker.shutdown()
        broker.server_close()
        thread.join(timeout=5.0)
