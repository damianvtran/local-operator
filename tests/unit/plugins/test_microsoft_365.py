"""Unit tests for the built-in Microsoft 365 native VirtualMcpServer plugin."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.harness.types import ToolContext
from local_operator.plugins._native_runtime import PluginApiError
from local_operator.plugins.accounts import (
    MICROSOFT_365_AUTH_PROVIDER,
    MICROSOFT_PERSONAL_TENANT_ID,
    upsert_plugin_account,
)
from local_operator.plugins.microsoft_365 import (
    Microsoft365VirtualServer,
    _validate_presigned_url,
)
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


@pytest.mark.asyncio
async def test_microsoft_wave1_remediation_security_and_upload_regressions(tmp_path: Path) -> None:
    """Regressions for B2, B3, M1, M2, n1 on Microsoft 365."""
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    _seed_microsoft_accounts(tmp_path, store)

    # B3: _validate_presigned_url strictly requires public HTTPS on port 443 with no userinfo
    for unsafe_url in (
        "http://127.0.0.1:8080/internal-admin",
        "http://localhost/callback",
        "https://127.0.0.1/secret",
        "https://169.254.169.254/latest/meta-data",
        "https://user:pass@storage.live.com/file?sig=1",
        "https://storage.live.com:8443/file?sig=1",
    ):
        with pytest.raises(PluginApiError) as exc_info:
            _validate_presigned_url(unsafe_url, label="OneDrive")
        assert exc_info.value.code == "unsafe_url"

    assert (
        _validate_presigned_url("https://storage.live.com/presigned?sig=ok", label="OneDrive")
        == "https://storage.live.com/presigned?sig=ok"
    )

    seen_calls: list[tuple[str, str]] = []
    secret_query = "TOP_SECRET_TEMPAUTH_VALUE_9999"
    mode = {"download": "connect_error", "upload": "unfinalized"}

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_calls.append((request.method, url))
        if request.method == "GET" and url.endswith("/v1.0/me/drive/items/f-net"):
            return httpx.Response(200, json={"id": "f-net", "name": "secret.txt", "size": 10})
        if request.method == "GET" and url.endswith("/v1.0/me/drive/items/f-net/content"):
            return httpx.Response(
                302,
                headers={
                    "Location": f"https://storage.live.com/blob/secret.txt?tempauth={secret_query}"
                },
            )
        if request.method == "GET" and "storage.live.com/blob/secret.txt" in url:
            if mode["download"] == "connect_error":
                raise httpx.ConnectError(f"Failed connecting to {url}", request=request)
            # Second redirect (non-2xx) must fail instead of returning empty body
            return httpx.Response(302, headers={"Location": "https://storage.live.com/other"})

        if request.method == "POST" and "/createUploadSession" in url:
            return httpx.Response(
                200,
                json={
                    "uploadUrl": f"https://upload.sharepoint.com/session/1?tempauth={secret_query}"
                },
            )
        if request.method == "PUT" and "upload.sharepoint.com/session/1" in url:
            if mode["upload"] == "connect_error":
                raise httpx.ConnectError(f"Connection reset on {url}", request=request)
            # Always returns 202 (unfinalized upload!)
            return httpx.Response(202, json={"nextExpectedRanges": ["2048-"]})

        # Empty listing responses for n1
        if request.method == "GET" and (
            "/v1.0/me/messages" in url
            or "/v1.0/me/events" in url
            or "/search(q=" in url
            or "/v1.0/sites" in url
        ):
            return httpx.Response(200, json={"value": []})
        return httpx.Response(404)

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
            server = Microsoft365VirtualServer(
                config_root=tmp_path,
                auth_store=store,
                http_client=http,
                simple_upload_limit_bytes=1024,
                upload_chunk_bytes=1024,
            )
            tools = _tool_map(server)
            ctx = ToolContext(cwd=str(tmp_path))

            # B2: dot-segments, slashes, backslashes, control chars rejected BEFORE any HTTP call
            for tool_name, bad_args in (
                ("mail_send_draft", {"message_id": "..", "account": "Contoso"}),
                ("onedrive_read_file", {"item_id": "..", "account": "Contoso"}),
                ("onedrive_read_file", {"item_id": "a/b", "account": "Contoso"}),
                (
                    "onedrive_upload_file",
                    {"parent_id": "f1", "name": "..", "content": "x", "account": "Contoso"},
                ),
                (
                    "onedrive_upload_file",
                    {"parent_id": "f1", "name": "a/b", "content": "x", "account": "Contoso"},
                ),
                ("onedrive_list_children", {"path": r"docs\..\secret", "account": "Contoso"}),
                ("onedrive_create_folder", {"name": "bad/name", "account": "Contoso"}),
            ):
                err = await tools[tool_name].execute("b2", bad_args, None, None, ctx)
                assert err.is_error is True, f"{tool_name} must reject {bad_args}"
                assert err.details is not None and err.details["code"] == "invalid_args"
            assert seen_calls == []

            # M1: CRLF in email recipient or subject rejected upfront as invalid_args
            bad_mail = await tools["mail_send_message"].execute(
                "m1a",
                {
                    "to": "vp@contoso.com\r\nBcc: evil@attacker.example",
                    "subject": "Hi",
                    "body": "Body",
                    "account": "Contoso",
                },
                None,
                None,
                ctx,
            )
            assert bad_mail.is_error is True
            assert bad_mail.details is not None and bad_mail.details["code"] == "invalid_args"

            bad_draft = await tools["mail_create_draft"].execute(
                "m1b",
                {
                    "to": "vp@contoso.com",
                    "subject": "Bad\nSubject",
                    "body": "Body",
                    "account": "Contoso",
                },
                None,
                None,
                ctx,
            )
            assert bad_draft.is_error is True
            assert bad_draft.details is not None and bad_draft.details["code"] == "invalid_args"
            assert seen_calls == []

            # M2: ConnectError during 302 redirect download must NEVER leak ?tempauth=... secret!
            dl_err = await tools["onedrive_read_file"].execute(
                "m2a", {"item_id": "f-net", "account": "Contoso"}, None, None, ctx
            )
            assert dl_err.is_error is True
            assert dl_err.details is not None and dl_err.details["code"] == "network_error"
            assert secret_query not in dl_err.content[0].text

            # M2: Non-2xx after redirect (e.g. second 302) fails cleanly
            mode["download"] = "second_redirect"
            dl_302 = await tools["onedrive_read_file"].execute(
                "m2b", {"item_id": "f-net", "account": "Contoso"}, None, None, ctx
            )
            assert dl_302.is_error is True
            assert dl_302.details is not None and dl_302.details["code"] == "download_failed"

            # M2: Unfinalized upload session (final chunk returns 202) fails with upload_failed
            big_file = tmp_path / "unfin.bin"
            big_file.write_bytes(b"B" * 2048)
            up_unfin = await tools["onedrive_upload_file"].execute(
                "m2c",
                {
                    "file_path": str(big_file),
                    "remote_path": "Uploads/unfin.bin",
                    "account": "Contoso",
                },
                None,
                None,
                ctx,
            )
            assert up_unfin.is_error is True
            assert up_unfin.details is not None and up_unfin.details["code"] == "upload_failed"

            # M2: ConnectError on chunk PUT must NEVER leak uploadUrl ?tempauth=... secret!
            mode["upload"] = "connect_error"
            up_net = await tools["onedrive_upload_file"].execute(
                "m2d",
                {
                    "file_path": str(big_file),
                    "remote_path": "Uploads/unfin.bin",
                    "account": "Contoso",
                },
                None,
                None,
                ctx,
            )
            assert up_net.is_error is True
            assert up_net.details is not None and up_net.details["code"] == "network_error"
            assert secret_query not in up_net.content[0].text

            # n1: Empty results include account ID in details
            expected_id = "22222222-3333-4444-5555-666666666666:oid-work"
            for tool_name, t_args in (
                ("mail_search", {"account": "Contoso"}),
                ("calendar_list_events", {"account": "Contoso"}),
                ("onedrive_search", {"query": "missing", "account": "Contoso"}),
                ("sharepoint_list_sites", {"account": "Contoso"}),
            ):
                empty_res = await tools[tool_name].execute("n1", t_args, None, None, ctx)
                assert empty_res.is_error is False
                assert empty_res.details is not None and empty_res.details["account"] == expected_id
    finally:
        store.close()
