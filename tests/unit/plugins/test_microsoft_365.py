"""Unit tests for the built-in Microsoft 365 native VirtualMcpServer plugin."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.harness.types import ToolContext
from local_operator.plugins.accounts import (
    MICROSOFT_365_AUTH_PROVIDER,
    MICROSOFT_PERSONAL_TENANT_ID,
    upsert_plugin_account,
)
from local_operator.plugins.microsoft_365 import Microsoft365VirtualServer
from local_operator.providers.auth_store import AuthStore


def _seed_microsoft_accounts(tmp_path: Path, store: AuthStore) -> None:
    future = int(time.time() * 1000) + 3_600_000
    upsert_plugin_account(
        MICROSOFT_365_AUTH_PROVIDER,
        {
            "account_id": f"{MICROSOFT_PERSONAL_TENANT_ID}:oid-personal",
            "email": "damian@outlook.com",
            "display_name": "Damian Personal",
            "domain": "outlook.com",
            "tenant_id": MICROSOFT_PERSONAL_TENANT_ID,
            "account_type": "personal",
            "bundles": ["mail_read_draft", "mail_send", "calendar", "onedrive"],
            "scopes": [
                "openid",
                "profile",
                "email",
                "offline_access",
                "User.Read",
                "Mail.ReadWrite",
                "Mail.Send",
                "Calendars.ReadWrite",
                "Files.ReadWrite",
            ],
            "access": "tok-ms-personal",
            "refresh": "rt-ms-personal",
            "expires": future,
            "client_mode": "public_pkce",
            "client_id": "ms-client-uuid",
        },
        label="Personal",
        make_default=True,
        config_root=tmp_path,
        auth_store=store,
    )
    upsert_plugin_account(
        MICROSOFT_365_AUTH_PROVIDER,
        {
            "account_id": "22222222-3333-4444-5555-666666666666:oid-work",
            "email": "damian@contoso.com",
            "display_name": "Damian Contoso",
            "domain": "contoso.com",
            "tenant_id": "22222222-3333-4444-5555-666666666666",
            "account_type": "work_school",
            "bundles": ["mail_read_draft", "mail_send", "calendar", "onedrive", "sharepoint"],
            "scopes": [
                "openid",
                "profile",
                "email",
                "offline_access",
                "User.Read",
                "Mail.ReadWrite",
                "Mail.Send",
                "Calendars.ReadWrite",
                "Files.ReadWrite",
                "Sites.Read.All",
            ],
            "access": "tok-ms-work",
            "refresh": "rt-ms-work",
            "expires": future,
            "client_mode": "public_pkce",
            "client_id": "ms-client-uuid",
        },
        label="Contoso",
        config_root=tmp_path,
        auth_store=store,
    )


def _tool_map(server: Microsoft365VirtualServer) -> dict[str, Any]:
    return {t.name: t for t in server.build_tools()}


@pytest.mark.asyncio
async def test_microsoft_parallel_personal_and_work_and_disambiguation(tmp_path: Path) -> None:
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    _seed_microsoft_accounts(tmp_path, store)

    seen_auth: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        seen_auth.append(auth)
        if "/v1.0/me/messages" in str(request.url):
            if auth == "Bearer tok-ms-personal":
                return httpx.Response(
                    200,
                    json={
                        "value": [
                            {
                                "id": "p-msg-1",
                                "subject": "Family Dinner",
                                "from": {"emailAddress": {"address": "mom@outlook.com"}},
                                "receivedDateTime": "2026-12-08T18:00:00Z",
                                "bodyPreview": "See you Sunday!",
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "value": [
                        {
                            "id": "w-msg-1",
                            "subject": "Enterprise Roadmap",
                            "from": {"emailAddress": {"address": "vp@contoso.com"}},
                            "receivedDateTime": "2026-12-08T19:00:00Z",
                            "bodyPreview": "Q1 milestones attached",
                        }
                    ]
                },
            )
        return httpx.Response(404)

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
            server = Microsoft365VirtualServer(
                config_root=tmp_path, auth_store=store, http_client=http
            )
            assert server.status() == "connected"
            tools = _tool_map(server)
            ctx = ToolContext(cwd=str(tmp_path))

            # Parallel calls across Personal MSA + Work Entra accounts
            res_p, res_w = await asyncio.gather(
                tools["mail_search"].execute(
                    "m1", {"query": "dinner", "account": "Personal"}, None, None, ctx
                ),
                tools["mail_search"].execute(
                    "m2", {"query": "roadmap", "account": "Contoso"}, None, None, ctx
                ),
            )
            assert res_p.is_error is False and "Family Dinner" in res_p.content[0].text
            assert res_w.is_error is False and "Enterprise Roadmap" in res_w.content[0].text
            assert "Bearer tok-ms-personal" in seen_auth
            assert "Bearer tok-ms-work" in seen_auth

            # Send/reply/share/delete refuse when account is omitted and >=2 accounts connected
            for tool_name, args in (
                ("mail_send_message", {"to": "bob@contoso.com", "subject": "Hi", "body": "Body"}),
                ("mail_send_draft", {"message_id": "d1"}),
                ("mail_reply_message", {"message_id": "m1", "comment": "Thanks!"}),
                ("calendar_delete_event", {"event_id": "ev1"}),
                ("onedrive_share_item", {"item_id": "item-1"}),
                (
                    "calendar_create_event",
                    {
                        "subject": "Review",
                        "start": "2026-12-10T10:00:00",
                        "end": "2026-12-10T11:00:00",
                        "attendees": ["vp@contoso.com"],
                    },
                ),
            ):
                refusal = await tools[tool_name].execute("ref", args, None, None, ctx)
                assert refusal.is_error is True, f"{tool_name} must require explicit account"
                assert refusal.details["code"] == "explicit_account_required"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_microsoft_mail_calendar_onedrive_chunked_and_sharepoint(tmp_path: Path) -> None:
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    _seed_microsoft_accounts(tmp_path, store)

    seen_requests: list[tuple[str, str, dict[str, str]]] = []
    session_chunks: list[tuple[str, bool, int]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_requests.append((request.method, url, dict(request.headers)))

        # Mail draft, send, reply
        if request.method == "POST" and url.endswith("/v1.0/me/messages"):
            return httpx.Response(201, json={"id": "draft-ms-1"})
        if request.method == "POST" and url.endswith("/v1.0/me/sendMail"):
            return httpx.Response(202)
        if request.method == "POST" and url.endswith("/v1.0/me/messages/w-msg-1/reply"):
            return httpx.Response(202)

        # Calendar /calendarView when range given
        if request.method == "GET" and "/v1.0/me/calendarView" in url:
            return httpx.Response(
                200,
                json={
                    "value": [
                        {
                            "id": "ev-view-1",
                            "subject": "Sprint Planning",
                            "start": {"dateTime": "2026-12-10T09:00:00"},
                            "end": {"dateTime": "2026-12-10T10:00:00"},
                        }
                    ]
                },
            )

        # OneDrive read file with 302 pre-signed storage redirect (must NOT forward Bearer!)
        if request.method == "GET" and url.endswith("/v1.0/me/drive/items/od-file-1"):
            return httpx.Response(200, json={"id": "od-file-1", "name": "notes.md", "size": 17})
        if request.method == "GET" and url.endswith("/v1.0/me/drive/items/od-file-1/content"):
            return httpx.Response(
                302,
                headers={"Location": "https://storage.live.com/presigned/notes.md?sig=abc"},
            )
        if request.method == "GET" and url == "https://storage.live.com/presigned/notes.md?sig=abc":
            assert "authorization" not in {k.lower() for k in request.headers}
            return httpx.Response(200, content=b"# Notes from OD\n")

        # OneDrive simple PUT upload
        if request.method == "PUT" and "/v1.0/me/drive/root:/Docs/small.txt:/content" in url:
            return httpx.Response(201, json={"id": "od-small-1", "name": "small.txt"})

        # OneDrive createUploadSession + chunk PUTs (must NOT include Authorization header!)
        if request.method == "POST" and "/createUploadSession" in url:
            return httpx.Response(
                200,
                json={"uploadUrl": "https://upload.sharepoint.com/session/upload-99"},
            )
        if request.method == "PUT" and url == "https://upload.sharepoint.com/session/upload-99":
            has_auth = "authorization" in {k.lower() for k in request.headers}
            cr = request.headers.get("Content-Range", "")
            session_chunks.append((cr, has_auth, len(request.content)))
            if len(session_chunks) == 1:
                return httpx.Response(202, json={"nextExpectedRanges": ["327680-"]})
            return httpx.Response(201, json={"id": "od-large-2", "name": "big.bin"})

        # SharePoint sites & search
        if request.method == "GET" and "/v1.0/sites?" in url:
            return httpx.Response(
                200,
                json={
                    "value": [
                        {
                            "id": "site-eng-1",
                            "displayName": "Engineering",
                            "webUrl": "https://contoso.sharepoint.com/sites/eng",
                        }
                    ]
                },
            )
        if request.method == "POST" and url.endswith("/v1.0/search/query"):
            return httpx.Response(
                200,
                json={
                    "value": [
                        {
                            "hitsContainers": [
                                {
                                    "hits": [
                                        {
                                            "hitId": "h1",
                                            "summary": "RFC design document",
                                            "resource": {
                                                "name": "RFC.docx",
                                                "webUrl": "https://contoso.sharepoint.com/RFC.docx",
                                            },
                                        }
                                    ]
                                }
                            ]
                        }
                    ]
                },
            )

        return httpx.Response(404, json={"error": {"message": f"unhandled {request.method} {url}"}})

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
            server = Microsoft365VirtualServer(
                config_root=tmp_path,
                auth_store=store,
                http_client=http,
                simple_upload_limit_bytes=350 * 1024,
                upload_chunk_bytes=320 * 1024,
            )
            tools = _tool_map(server)
            ctx = ToolContext(cwd=str(tmp_path))

            # Calendar call_approval_tier escalation
            cal_tool = tools["calendar_create_event"]
            assert cal_tool.approval_tier == "write"
            assert cal_tool.call_approval_tier({"subject": "Solo focus"}) == "write"
            assert (
                cal_tool.call_approval_tier({"subject": "Demo", "attendees": ["a@b.com"]}) == "exec"
            )

            # Mail draft, send, reply
            dr = await tools["mail_create_draft"].execute(
                "d1",
                {"to": "vp@contoso.com", "subject": "Draft", "body": "Hi", "account": "Contoso"},
                None,
                None,
                ctx,
            )
            assert dr.is_error is False and "draft-ms-1" in dr.content[0].text

            sn = await tools["mail_send_message"].execute(
                "s1",
                {"to": "vp@contoso.com", "subject": "Update", "body": "Done", "account": "Contoso"},
                None,
                None,
                ctx,
            )
            assert sn.is_error is False

            rp = await tools["mail_reply_message"].execute(
                "r1",
                {"message_id": "w-msg-1", "comment": "Sounds great!", "account": "Contoso"},
                None,
                None,
                ctx,
            )
            assert rp.is_error is False

            # Calendar uses /calendarView when start_datetime & end_datetime provided
            ev_res = await tools["calendar_list_events"].execute(
                "cv1",
                {
                    "start_datetime": "2026-12-10T00:00:00Z",
                    "end_datetime": "2026-12-11T00:00:00Z",
                    "account": "Contoso",
                },
                None,
                None,
                ctx,
            )
            assert ev_res.is_error is False
            assert "Sprint Planning" in ev_res.content[0].text

            # OneDrive read follows 302 without forwarding Graph Authorization header
            od_read = await tools["onedrive_read_file"].execute(
                "od1", {"item_id": "od-file-1", "account": "Contoso"}, None, None, ctx
            )
            assert od_read.is_error is False
            assert "# Notes from OD" in od_read.content[0].text

            # OneDrive simple upload
            small_f = tmp_path / "small.txt"
            small_f.write_text("simple onedrive upload", encoding="utf-8")
            od_up1 = await tools["onedrive_upload_file"].execute(
                "od2",
                {"file_path": str(small_f), "remote_path": "Docs/small.txt", "account": "Contoso"},
                None,
                None,
                ctx,
            )
            assert od_up1.is_error is False
            assert od_up1.details["upload_mode"] == "simple"

            # OneDrive upload session (>350 KiB threshold, 320 KiB chunks, no auth header)
            big_f = tmp_path / "big.bin"
            big_f.write_bytes(b"Z" * (450 * 1024))
            od_up2 = await tools["onedrive_upload_file"].execute(
                "od3",
                {"file_path": str(big_f), "remote_path": "Uploads/big.bin", "account": "Contoso"},
                None,
                None,
                ctx,
            )
            assert od_up2.is_error is False
            assert od_up2.details["upload_mode"] == "upload_session"
            assert len(session_chunks) == 2
            assert session_chunks[0] == (
                f"bytes 0-{320 * 1024 - 1}/{450 * 1024}",
                False,
                320 * 1024,
            )
            assert session_chunks[1] == (
                f"bytes {320 * 1024}-{450 * 1024 - 1}/{450 * 1024}",
                False,
                130 * 1024,
            )

            # SharePoint sites & search succeed on Contoso (has Sites.Read.All)
            sp_sites = await tools["sharepoint_list_sites"].execute(
                "sp1", {"account": "Contoso"}, None, None, ctx
            )
            assert sp_sites.is_error is False
            assert "Engineering" in sp_sites.content[0].text

            sp_search = await tools["sharepoint_search"].execute(
                "sp2", {"query": "RFC", "account": "Contoso"}, None, None, ctx
            )
            assert sp_search.is_error is False
            assert "RFC.docx" in sp_search.content[0].text

            # SharePoint refused with actionable missing-scope error on Personal (no Sites.Read.All)
            sp_missing = await tools["sharepoint_list_sites"].execute(
                "sp3", {"account": "Personal"}, None, None, ctx
            )
            assert sp_missing.is_error is True
            assert sp_missing.details["code"] == "missing_scope"
            assert "sharepoint" in sp_missing.content[0].text
    finally:
        store.close()
