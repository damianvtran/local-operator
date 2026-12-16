"""Tests for mobile relay Voice Lock profile endpoints and capability advertisement.

Covers:
- ``capabilities.voice_profiles == 1`` on the authenticated ``GET /api/sessions`` payload.
- ``GET /api/voice-profiles``: cookie auth gate, strict personal-OAuth enforcement
  (org/tenant API keys and ambient ``RADIENT_API_KEY`` rejected with 403
  ``personal_auth_required``; non-canonical hub refused with 400), live
  ``stt.voice_lock.*`` config read, happy path with default and upstream
  ``max_samples_per_profile``, and upstream ``APIError`` passthrough.
- ``POST /api/voice-profiles/{profile_id}/samples``: auth + same-origin CSRF gate,
  strict ``profile_id`` validation (400 ``invalid_profile_id``), 10 MiB RAM-only
  upload ceiling with zero ``/tmp`` rollover (413 ``payload_too_large``), empty /
  missing / unsupported MIME rejections (422), mobile ``audio/mp4`` and
  ``audio/x-m4a`` happy paths (both ``audio`` and ``file`` multipart fields), and
  promoted upstream quality/error codes via ``extract_radient_enrollment_error``.
"""

from __future__ import annotations

import json
import tempfile as _tempfile
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest
import yaml
from starlette.requests import Request as StarletteRequest
from starlette.testclient import TestClient

from local_operator.mobile import daemon as daemon_mod
from local_operator.mobile import stt as mobile_stt
from local_operator.mobile.daemon import MobileDaemon, build_app
from local_operator.providers.auth_store import AuthStore, OAuthAccess

_FAKE_M4A_BYTES = b"\x00\x00\x00\x1cftypM4A \x00\x00\x00\x00M4A mp42isom" + b"\x11" * 128


class _FakeHub:
    """Loopback HTTP server recording Radient voice-profile requests."""

    def __init__(self, responder: Callable[[dict[str, Any]], tuple[int, Any]]) -> None:
        self.requests: list[dict[str, Any]] = []
        self._responder = responder

        outer = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _handle(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length > 0 else b""
                req_record = {
                    "method": method,
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                }
                outer.requests.append(req_record)
                status, payload = outer._responder(req_record)
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                self._handle("GET")

            def do_POST(self) -> None:
                self._handle("POST")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}/v1"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def fake_hub():
    hubs: list[_FakeHub] = []

    def _make(responder: Callable[[dict[str, Any]], tuple[int, Any]]) -> _FakeHub:
        hub = _FakeHub(responder)
        hubs.append(hub)
        return hub

    yield _make
    for hub in hubs:
        hub.close()


@pytest.fixture(autouse=True)
def _isolated_relay_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    cfg = tmp_path / ".local-operator"
    cfg.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.delenv("RADIENT_API_KEY", raising=False)
    monkeypatch.delenv("RADIENT_API_BASE_URL", raising=False)
    monkeypatch.delenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", raising=False)
    mobile_stt._reset_availability_cache()
    yield cfg
    mobile_stt._reset_availability_cache()


def _client(password: str = "pw123") -> TestClient:
    return TestClient(build_app(MobileDaemon(port=0, password=password)), follow_redirects=False)


def _logged_in() -> TestClient:
    client = _client()
    resp = client.post("/login", data={"password": "pw123"})
    assert resp.status_code == 303
    return client


def _personal_oauth(token: str = "personal-jwt-token") -> OAuthAccess:
    return OAuthAccess(
        access_token=token,
        credential_id=1,
        kind="oauth",
        account_id="acct_human_mobile",
    )


def _patch_personal_oauth(
    monkeypatch: pytest.MonkeyPatch, access: OAuthAccess | None = None
) -> None:
    resolved = _personal_oauth() if access is None else access

    async def _fake_oauth(*args: Any, **kwargs: Any) -> OAuthAccess | None:
        return resolved

    monkeypatch.setattr(
        "local_operator.providers.radient_credentials.resolve_radient_oauth_access",
        _fake_oauth,
    )


def test_list_payload_advertises_voice_profiles_capability() -> None:
    with _logged_in() as client:
        resp = client.get("/api/sessions")
        assert resp.status_code == 200
        capabilities = resp.json()["capabilities"]
        assert capabilities["voice_profiles"] == 1


def test_voice_profiles_list_requires_auth_gate() -> None:
    with _client() as client:
        resp = client.get("/api/voice-profiles")
        assert resp.status_code == 401


def test_voice_profiles_list_rejects_org_api_key_and_env_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_hub: Any
) -> None:
    """Strictly personal OAuth only: stored API key and env RADIENT_API_KEY are refused."""
    hub = fake_hub(lambda _req: (200, {"msg": "ok", "result": {"profiles": []}}))
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    monkeypatch.setenv("RADIENT_API_KEY", "org-env-api-key")

    cfg = tmp_path / ".local-operator"
    store = AuthStore(db_path=cfg / "auth.db")
    try:
        store.upsert_credential("radient", {"type": "api_key", "key": "org-stored-api-key"})
    finally:
        store.close()

    with _logged_in() as client:
        resp = client.get("/api/voice-profiles")
        assert resp.status_code == 403
        assert resp.headers.get("cache-control") == "no-store"
        body = resp.json()
        assert body["code"] == "personal_auth_required"
        assert "personal Radient account" in body["error"]
        assert hub.requests == []


def test_voice_profiles_list_refuses_noncanonical_base_without_opt_in(
    monkeypatch: pytest.MonkeyPatch, fake_hub: Any
) -> None:
    hub = fake_hub(lambda _req: (200, {"msg": "ok", "result": {"profiles": []}}))
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    # Deliberately omit RADIENT_ORG_ALLOW_NONCANONICAL_BASE.

    with _logged_in() as client:
        resp = client.get("/api/voice-profiles")
        assert resp.status_code == 400
        assert resp.headers.get("cache-control") == "no-store"
        body = resp.json()
        assert body["code"] == "personal_auth_required"
        assert hub.requests == []


def test_voice_profiles_list_happy_path_returns_profiles_voice_lock_and_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_hub: Any
) -> None:
    cfg = tmp_path / ".local-operator"
    (cfg / "config.yml").write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "values": {
                    "stt": {
                        "voice_lock": {
                            "mode": "voiceprint",
                            "profile_id": "vp_mobile_1",
                            "sensitivity": "strict",
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    hub_response: dict[str, Any] = {
        "profiles": [
            {
                "id": "vp_mobile_1",
                "label": "My Voice",
                "vector_count": 2,
                "is_default": True,
                "sensitivity": "strict",
            }
        ]
    }

    def responder(req: dict[str, Any]) -> tuple[int, Any]:
        assert req["method"] == "GET"
        assert req["path"] == "/v1/tools/voice-profiles"
        assert req["headers"].get("authorization") == "Bearer personal-jwt-token"
        return 200, {"msg": "ok", "result": hub_response}

    hub = fake_hub(responder)
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    _patch_personal_oauth(monkeypatch)

    with _logged_in() as client:
        resp = client.get("/api/voice-profiles")
        assert resp.status_code == 200, resp.text
        assert resp.headers.get("cache-control") == "no-store"
        assert resp.json() == {
            "profiles": hub_response["profiles"],
            "voice_lock": {
                "mode": "voiceprint",
                "profile_id": "vp_mobile_1",
                "sensitivity": "strict",
            },
            "max_samples_per_profile": 8,
        }

        # When Radient includes an explicit max_samples_per_profile, forward it.
        hub_response["max_samples_per_profile"] = 12
        resp2 = client.get("/api/voice-profiles")
        assert resp2.status_code == 200
        assert resp2.json()["max_samples_per_profile"] == 12


def test_voice_profiles_list_maps_upstream_api_errors(
    monkeypatch: pytest.MonkeyPatch, fake_hub: Any
) -> None:
    hub = fake_hub(
        lambda _req: (
            503,
            {"error": "Speaker isolation service unavailable.", "code": "isolation_unavailable"},
        )
    )
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    _patch_personal_oauth(monkeypatch)

    with _logged_in() as client:
        resp = client.get("/api/voice-profiles")
        assert resp.status_code == 503
        assert resp.headers.get("cache-control") == "no-store"
        assert resp.json() == {
            "error": "Speaker isolation service unavailable.",
            "code": "isolation_unavailable",
        }


def test_add_sample_requires_auth_and_blocks_cross_origin() -> None:
    with _client() as client:
        unauth = client.post(
            "/api/voice-profiles/vp_1/samples",
            files={"audio": ("phone.m4a", _FAKE_M4A_BYTES, "audio/mp4")},
        )
        assert unauth.status_code == 401

        client.post("/login", data={"password": "pw123"})
        cross = client.post(
            "/api/voice-profiles/vp_1/samples",
            headers={"origin": "https://evil.example"},
            files={"audio": ("phone.m4a", _FAKE_M4A_BYTES, "audio/mp4")},
        )
        assert cross.status_code == 403


@pytest.mark.parametrize(
    "bad_id",
    [
        "vp..1",
        "vp.1",
        ".hidden",
        "vp%20space",
        "vp$bad",
        "a" * 129,
    ],
)
def test_add_sample_rejects_invalid_profile_id_with_400(
    bad_id: str, monkeypatch: pytest.MonkeyPatch, fake_hub: Any
) -> None:
    hub = fake_hub(lambda _req: (200, {"msg": "ok", "result": {"id": "never"}}))
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    _patch_personal_oauth(monkeypatch)

    with _logged_in() as client:
        resp = client.post(
            f"/api/voice-profiles/{bad_id}/samples",
            files={"audio": ("phone.m4a", _FAKE_M4A_BYTES, "audio/mp4")},
        )
        assert resp.status_code == 400
        assert resp.headers.get("cache-control") == "no-store"
        assert resp.json()["code"] == "invalid_profile_id"
        assert hub.requests == []


def test_add_sample_blocks_encoded_path_separator_traversal(
    monkeypatch: pytest.MonkeyPatch, fake_hub: Any
) -> None:
    """Percent-encoded slash traversal never reaches Radient."""
    hub = fake_hub(lambda _req: (200, {"msg": "ok", "result": {"id": "never"}}))
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    _patch_personal_oauth(monkeypatch)

    with _logged_in() as client:
        resp = client.post(
            "/api/voice-profiles/..%2Fadmin/samples",
            files={"audio": ("phone.m4a", _FAKE_M4A_BYTES, "audio/mp4")},
        )
        assert resp.status_code in (400, 404)
        assert hub.requests == []


def test_add_sample_rejects_oversized_upload_without_tmp_rollover(
    monkeypatch: pytest.MonkeyPatch, fake_hub: Any
) -> None:
    """Enforces the 10 MiB hard memory-only ceiling with zero SpooledTemporaryFile rollover."""
    rollovers: list[int] = []
    orig_rollover = _tempfile.SpooledTemporaryFile.rollover

    def spy_rollover(self: Any, *args: Any, **kwargs: Any) -> Any:
        rollovers.append(1)
        return orig_rollover(self, *args, **kwargs)

    monkeypatch.setattr(_tempfile.SpooledTemporaryFile, "rollover", spy_rollover)

    hub = fake_hub(lambda _req: (200, {"msg": "ok", "result": {"id": "vp_1", "vector_count": 3}}))
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    _patch_personal_oauth(monkeypatch)

    with _logged_in() as client:
        # 1. Declared Content-Length over cap refuses before parsing even broken multipart.
        over_cl = (
            daemon_mod.VOICE_PROFILE_MAX_FILE_BYTES + daemon_mod.VOICE_PROFILE_MULTIPART_SLACK + 1
        )
        r_cl = client.post(
            "/api/voice-profiles/vp_1/samples",
            content=b"not-valid-multipart",
            headers={
                "content-type": "multipart/form-data; boundary=never-closed",
                "content-length": str(over_cl),
            },
        )
        assert r_cl.status_code == 413
        assert r_cl.headers.get("cache-control") == "no-store"
        assert r_cl.json()["code"] == "payload_too_large"

        # 2. Exact 10 MiB + 1 byte audio file (total body <= 10 MiB + 256 KiB slack)
        #    is caught by _BoundedMemoryFile in RAM with zero disk rollover.
        too_big = b"\x01" * (daemon_mod.VOICE_PROFILE_MAX_FILE_BYTES + 1)
        r_mem = client.post(
            "/api/voice-profiles/vp_1/samples",
            files={"audio": ("huge.m4a", too_big, "audio/mp4")},
        )
        assert r_mem.status_code == 413
        assert r_mem.json()["code"] == "payload_too_large"
        assert rollovers == []
        assert hub.requests == []

        # 3. Valid 2 MiB clip (> Starlette's 1 MiB SpooledTemporaryFile threshold)
        #    succeeds strictly in RAM with zero /tmp rollover.
        two_mib = b"\x00\x00\x00\x1cftypM4A " + b"\x02" * (2 * 1024 * 1024 - 12)
        r_2m = client.post(
            "/api/voice-profiles/vp_1/samples",
            files={"audio": ("phone-2m.m4a", two_mib, "audio/mp4")},
        )
        assert r_2m.status_code == 200, r_2m.text
        assert rollovers == [], "2 MiB calibration clip must never roll to /tmp"


@pytest.mark.asyncio
async def test_add_sample_streaming_chunked_oversize_aborts_early_without_rollover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunked >10 MiB upload with no Content-Length aborts mid-stream without touching /tmp."""
    rollovers: list[int] = []
    orig_rollover = _tempfile.SpooledTemporaryFile.rollover

    def spy_rollover(self: Any, *args: Any, **kwargs: Any) -> Any:
        rollovers.append(1)
        return orig_rollover(self, *args, **kwargs)

    monkeypatch.setattr(_tempfile.SpooledTemporaryFile, "rollover", spy_rollover)

    boundary = b"----MobileVoiceLockBoundary"
    prefix = (
        b"--"
        + boundary
        + b'\r\nContent-Disposition: form-data; name="audio"; filename="huge.m4a"\r\n'
        b"Content-Type: audio/mp4\r\n\r\n"
    )
    suffix = b"\r\n--" + boundary + b"--\r\n"
    chunk_size = 256 * 1024
    total_chunks = 60  # 15 MiB
    bytes_yielded = 0
    sent_prefix = False
    chunks_sent = 0
    sent_suffix = False

    async def receive() -> dict[str, Any]:
        nonlocal bytes_yielded, sent_prefix, chunks_sent, sent_suffix
        if not sent_prefix:
            sent_prefix = True
            bytes_yielded += len(prefix)
            return {"type": "http.request", "body": prefix, "more_body": True}
        if chunks_sent < total_chunks:
            chunks_sent += 1
            data = b"\x03" * chunk_size
            bytes_yielded += len(data)
            return {"type": "http.request", "body": data, "more_body": True}
        if not sent_suffix:
            sent_suffix = True
            bytes_yielded += len(suffix)
            return {"type": "http.request", "body": suffix, "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/voice-profiles/vp_1/samples",
        "headers": [
            (b"content-type", b"multipart/form-data; boundary=" + boundary),
        ],
    }
    req = StarletteRequest(scope, receive)
    upload, refusal = await daemon_mod._read_voice_profile_sample_upload(req)
    assert upload is None
    assert refusal is not None
    status, code, body = refusal
    assert status == 413
    assert code == "payload_too_large"
    assert body["code"] == "payload_too_large"
    assert bytes_yielded < 11 * 1024 * 1024, f"Stream did not abort early: {bytes_yielded} bytes"
    assert rollovers == []


def test_add_sample_rejects_bad_multipart_empty_missing_and_unsupported_mime() -> None:
    with _logged_in() as client:
        # Non-multipart content-type
        r_ct = client.post(
            "/api/voice-profiles/vp_1/samples",
            content=b"{}",
            headers={"content-type": "application/json"},
        )
        assert r_ct.status_code == 422
        assert r_ct.headers.get("cache-control") == "no-store"
        assert r_ct.json()["code"] == "invalid_multipart"

        # Non-multipart form-encoded body
        r_form = client.post(
            "/api/voice-profiles/vp_1/samples",
            data={"note": "no-audio"},
        )
        assert r_form.status_code == 422
        assert r_form.json()["code"] == "invalid_multipart"

        # Valid multipart body with only a text field (no file part)
        boundary = b"----EmptyMultipartBoundary"
        multipart_no_file = (
            b"--"
            + boundary
            + b'\r\nContent-Disposition: form-data; name="note"\r\n\r\nno-audio\r\n'
            + b"--"
            + boundary
            + b"--\r\n"
        )
        r_missing = client.post(
            "/api/voice-profiles/vp_1/samples",
            content=multipart_no_file,
            headers={"content-type": f"multipart/form-data; boundary={boundary.decode()}"},
        )
        assert r_missing.status_code == 422
        assert r_missing.json()["code"] == "audio_missing"

        # Wrong upload field name
        r_wrong = client.post(
            "/api/voice-profiles/vp_1/samples",
            files={"other": ("phone.m4a", _FAKE_M4A_BYTES, "audio/mp4")},
        )
        assert r_wrong.status_code == 422
        assert r_wrong.json()["code"] == "audio_missing"

        # Empty audio bytes
        r_empty = client.post(
            "/api/voice-profiles/vp_1/samples",
            files={"audio": ("phone.m4a", b"", "audio/mp4")},
        )
        assert r_empty.status_code == 422
        assert r_empty.json()["code"] == "audio_empty"

        # Unsupported MIME type
        r_mime = client.post(
            "/api/voice-profiles/vp_1/samples",
            files={"audio": ("clip.bin", b"raw-bytes", "application/octet-stream")},
        )
        assert r_mime.status_code == 422
        assert r_mime.json()["code"] == "unsupported_media_type"
        assert "Unsupported audio format" in r_mime.json()["error"]


def test_add_sample_rejects_org_api_key_with_403(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_hub: Any
) -> None:
    hub = fake_hub(lambda _req: (200, {"msg": "ok", "result": {"id": "vp_1", "vector_count": 3}}))
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    monkeypatch.setenv("RADIENT_API_KEY", "org-env-api-key")

    cfg = tmp_path / ".local-operator"
    store = AuthStore(db_path=cfg / "auth.db")
    try:
        store.upsert_credential("radient", {"type": "api_key", "key": "org-stored-api-key"})
    finally:
        store.close()

    with _logged_in() as client:
        resp = client.post(
            "/api/voice-profiles/vp_1/samples",
            files={"audio": ("phone.m4a", _FAKE_M4A_BYTES, "audio/mp4")},
        )
        assert resp.status_code == 403
        assert resp.headers.get("cache-control") == "no-store"
        assert resp.json()["code"] == "personal_auth_required"
        assert hub.requests == []


def test_real_auth_store_personal_oauth_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_hub: Any
) -> None:
    """End-to-end unmocked AuthStore OAuth resolution for both mobile voice-profile routes."""

    def responder(req: dict[str, Any]) -> tuple[int, Any]:
        assert req["headers"].get("authorization") == "Bearer real-store-personal-jwt"
        if req["method"] == "GET" and req["path"] == "/v1/tools/voice-profiles":
            return 200, {
                "msg": "ok",
                "result": {
                    "profiles": [{"id": "vp_real", "label": "Phone+Desk", "vector_count": 2}]
                },
            }
        if req["method"] == "POST" and req["path"] == "/v1/tools/voice-profiles/vp_real/samples":
            return 200, {
                "msg": "added",
                "result": {"id": "vp_real", "label": "Phone+Desk", "vector_count": 3},
            }
        return 404, {"error": "unexpected"}

    hub = fake_hub(responder)
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")

    cfg = tmp_path / ".local-operator"
    store = AuthStore(db_path=cfg / "auth.db")
    try:
        store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": "real-store-personal-jwt",
                "refresh": "refresh-tok",
                "expires": 9_999_999_999_999,
            },
        )
    finally:
        store.close()

    with _logged_in() as client:
        r_list = client.get("/api/voice-profiles")
        assert r_list.status_code == 200, r_list.text
        assert r_list.json()["profiles"][0]["id"] == "vp_real"
        assert r_list.json()["max_samples_per_profile"] == 8

        r_add = client.post(
            "/api/voice-profiles/vp_real/samples",
            files={"audio": ("iphone.m4a", _FAKE_M4A_BYTES, "audio/x-m4a")},
        )
        assert r_add.status_code == 200, r_add.text
        assert r_add.headers.get("cache-control") == "no-store"
        assert r_add.json() == {
            "profile": {"id": "vp_real", "label": "Phone+Desk", "vector_count": 3}
        }
        assert len(hub.requests) == 2


@pytest.mark.parametrize(
    ("field_name", "filename", "uploaded_mime", "expected_mime", "expected_filename"),
    [
        ("audio", "ios-mic.m4a", "audio/mp4", "audio/mp4", "ios-mic.m4a"),
        ("audio", "ios-codec.m4a", "audio/mp4; codecs=mp4a.40.2", "audio/mp4", "ios-codec.m4a"),
        ("file", "android-mic.m4a", "audio/x-m4a", "audio/x-m4a", "android-mic.m4a"),
        ("audio", "C:\\Users\\phone\\clip.m4a", "audio/aac", "audio/aac", "clip.m4a"),
    ],
)
def test_add_sample_mobile_mime_happy_path(
    field_name: str,
    filename: str,
    uploaded_mime: str,
    expected_mime: str,
    expected_filename: str,
    monkeypatch: pytest.MonkeyPatch,
    fake_hub: Any,
) -> None:
    updated_profile = {
        "id": "vp_phone_1",
        "label": "My Voice",
        "vector_count": 3,
        "sensitivity": "standard",
    }

    def responder(req: dict[str, Any]) -> tuple[int, Any]:
        assert req["method"] == "POST"
        assert req["path"] == "/v1/tools/voice-profiles/vp_phone_1/samples"
        assert req["headers"].get("authorization") == "Bearer personal-jwt-token"
        assert f'filename="{expected_filename}"'.encode() in req["body"]
        assert f"Content-Type: {expected_mime}".encode() in req["body"]
        assert _FAKE_M4A_BYTES in req["body"]
        return 200, {"msg": "added", "result": updated_profile}

    hub = fake_hub(responder)
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    _patch_personal_oauth(monkeypatch)

    with _logged_in() as client:
        resp = client.post(
            "/api/voice-profiles/vp_phone_1/samples",
            files={field_name: (filename, _FAKE_M4A_BYTES, uploaded_mime)},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"profile": updated_profile}
        assert len(hub.requests) == 1


@pytest.mark.parametrize(
    ("status_code", "upstream_payload", "expected_code", "expected_sample_index"),
    [
        (
            400,
            {
                "error": "Audio sample is too short.",
                "code": "enrollment_audio_invalid",
                "details": {"reason": "enrollment_too_short", "sample_index": 0},
            },
            "enrollment_too_short",
            0,
        ),
        (
            400,
            {
                "error": "Background noise is too loud.",
                "code": "enrollment_audio_invalid",
                "details": {"reason": "enrollment_low_snr"},
            },
            "enrollment_low_snr",
            None,
        ),
        (
            400,
            {
                "error": "Microphone audio is clipped.",
                "code": "enrollment_audio_invalid",
                "details": {"reason": "enrollment_clipped", "sample_index": 0},
            },
            "enrollment_clipped",
            0,
        ),
        (
            400,
            {
                "error": "Multiple speakers detected in sample.",
                "code": "enrollment_audio_invalid",
                "details": {"reason": "enrollment_multi_speaker_detected", "sample_index": 0},
            },
            "enrollment_multi_speaker_detected",
            0,
        ),
        (
            409,
            {
                "error": "Maximum samples reached for this profile.",
                "code": "sample_limit_reached",
            },
            "sample_limit_reached",
            None,
        ),
        (
            404,
            {
                "error": "Voice profile not found.",
                "code": "voice_profile_not_found",
            },
            "voice_profile_not_found",
            None,
        ),
        (
            403,
            {
                "error": "Personal authentication required.",
                "code": "personal_auth_required",
            },
            "personal_auth_required",
            None,
        ),
        (
            503,
            {
                "error": "Speaker isolation backend unavailable.",
                "code": "isolation_unavailable",
            },
            "isolation_unavailable",
            None,
        ),
    ],
)
def test_add_sample_promotes_upstream_quality_and_error_codes(
    status_code: int,
    upstream_payload: dict[str, Any],
    expected_code: str,
    expected_sample_index: int | None,
    monkeypatch: pytest.MonkeyPatch,
    fake_hub: Any,
) -> None:
    hub = fake_hub(lambda _req: (status_code, upstream_payload))
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    _patch_personal_oauth(monkeypatch)

    with _logged_in() as client:
        resp = client.post(
            "/api/voice-profiles/vp_phone_1/samples",
            files={"audio": ("phone.m4a", _FAKE_M4A_BYTES, "audio/mp4")},
        )
        assert resp.status_code == status_code, resp.text
        assert resp.headers.get("cache-control") == "no-store"
        body = resp.json()
        assert body["code"] == expected_code
        assert body["error"] == upstream_payload["error"]
        if expected_sample_index is None:
            assert "sample_index" not in body
        else:
            assert body["sample_index"] == expected_sample_index


def test_upstream_injected_error_code_sanitized_in_logs_and_request_reason(
    monkeypatch: pytest.MonkeyPatch,
    fake_hub: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Newline-injected upstream error codes cannot forge log records or request reasons."""
    injected_code = "bad_code\nFAKE status=200"
    hub = fake_hub(lambda _req: (400, {"error": "Upstream rejected clip.", "code": injected_code}))
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    _patch_personal_oauth(monkeypatch)

    recorded_reasons: list[str] = []
    real_note_reason = daemon_mod.note_reason

    def spy_note_reason(scope: Any, reason: str) -> None:
        recorded_reasons.append(reason)
        real_note_reason(scope, reason)

    monkeypatch.setattr(daemon_mod, "note_reason", spy_note_reason)

    with _logged_in() as client:
        with caplog.at_level("WARNING", logger="local_operator.mobile.daemon"):
            r_list = client.get("/api/voice-profiles")
            r_add = client.post(
                "/api/voice-profiles/vp_phone_1/samples",
                files={"audio": ("phone.m4a", _FAKE_M4A_BYTES, "audio/mp4")},
            )

    assert r_list.status_code == 400
    assert r_list.headers.get("cache-control") == "no-store"
    assert r_add.status_code == 400
    assert r_add.headers.get("cache-control") == "no-store"

    upstream_lines = [
        record.getMessage()
        for record in caplog.records
        if "upstream refusal:" in record.getMessage()
    ]
    assert len(upstream_lines) == 2
    for line in upstream_lines:
        assert "\n" not in line
        assert "\r" not in line
        assert "code=bad_code FAKE status=200" in line

    assert recorded_reasons == ["bad_code FAKE status=200", "bad_code FAKE status=200"]
    for reason in recorded_reasons:
        assert "\n" not in reason
        assert "\r" not in reason


@pytest.mark.asyncio
async def test_read_voice_profile_sample_upload_ignores_non_ascii_unicode_content_length() -> None:
    """Non-ASCII Unicode digits (e.g. ``²``) in ASGI Content-Length do not raise ValueError."""
    boundary = b"----UnicodeCLBoundary"
    body_bytes = (
        b"--"
        + boundary
        + b'\r\nContent-Disposition: form-data; name="audio"; filename="phone.m4a"\r\n'
        b"Content-Type: audio/mp4\r\n\r\n" + _FAKE_M4A_BYTES + b"\r\n--" + boundary + b"--\r\n"
    )
    sent = False

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/voice-profiles/vp_1/samples",
        "headers": [
            (b"content-type", b"multipart/form-data; boundary=" + boundary),
            # U+00B2 ('²'): str.isdigit() is True, int('²') raises ValueError.
            (b"content-length", "²".encode("latin-1")),
        ],
    }
    req = StarletteRequest(scope, receive)
    upload, refusal = await daemon_mod._read_voice_profile_sample_upload(req)
    assert refusal is None
    assert upload == ("phone.m4a", _FAKE_M4A_BYTES, "audio/mp4")
