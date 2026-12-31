"""Wave-1 remediation regression tests for PR #6017 (P4 cloud runner/BFF/TUI).

Covers cross-lane refusal shapes, run_limit interpolation and no-number fallback,
silent-mapped non-200 behavior, camelCase bodies, canonical CRUD envelopes against
real response models, JSON + multipart upload BFF and runner upload containment,
runner `/sync` wire filtering and passive mirror cursor/mirror_committed rules,
repo clone validation + real local `git clone` idempotency, and picker/search cloud
rendering without hex ids or local-store reads.
"""

import base64
import json
import os
import subprocess
from typing import TYPE_CHECKING, Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_operator.remote_compute import runner as runner_mod
from local_operator.remote_compute.cloud_client import (
    CloudSessionSummary,
    StreamEpochTracker,
    _decode_sse_block,
)
from local_operator.remote_compute.cloud_tiers import (
    CLOUD_COPY_EN,
    cloud_status_label,
    tui_cloud_listing_summary,
)
from local_operator.remote_compute.errors import (
    InsufficientCredit,
    InvalidRequest,
    RemoteComputeError,
)
from local_operator.server.desktop import require_desktop
from local_operator.server.models.desktop_sessions import (
    DeletedSession,
    HistoryPage,
    InterruptReceipt,
    MessageAdmission,
    PinState,
    SessionSnapshot,
)
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.routes import desktop_cloud_sessions as bff
from local_operator.server.utils import cloud_facade as cf
from local_operator.tunnels.errors import LoginRequired

if TYPE_CHECKING:
    from local_operator.remote_compute.cloud_client import CloudComputeClient
    from local_operator.remote_compute.runner import RunnerControlClient


class _FakeUploadClient:
    def __init__(self) -> None:
        self.uploads: list[tuple[str, dict[str, Any]]] = []
        self.patches: list[tuple[str, dict[str, Any]]] = []
        self.fail_with: Exception | None = None

    async def aclose(self) -> None:
        return None

    async def upload_file(
        self,
        session_id: str,
        *,
        path: str | None = None,
        content_base64: str | None = None,
        data: bytes | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        raw = base64.b64decode(content_base64) if content_base64 is not None else (data or b"")
        self.uploads.append(
            (session_id, {"path": path, "content_base64": content_base64, "bytes": len(raw)})
        )
        if self.fail_with is not None:
            raise self.fail_with
        import hashlib

        return {
            "ok": True,
            "path": path or f"uploads/{kwargs.get('filename') or 'file.bin'}",
            "size": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    async def patch_session(self, session_id: str, **kwargs: Any) -> dict[str, Any]:
        self.patches.append((session_id, kwargs))
        if self.fail_with is not None:
            raise self.fail_with
        return {
            "session_id": session_id,
            "title": kwargs.get("title") or "Cloud one",
            "status": "hibernated",
            "compute_mode": kwargs.get("compute_mode") or "cheap",
            "pinned": bool(kwargs.get("pinned", False)),
        }

    async def get_session(self, session_id: str) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "title": "Cloud one",
            "status": "hibernated",
            "compute_mode": "cheap",
            "restore_state": "restored",
        }

    async def history(
        self, session_id: str, *, cursor: Any = None, limit: int = 100
    ) -> dict[str, Any]:
        return {
            "messages": [
                {"id": "m1", "role": "user", "text": "hello"},
                {"id": "m2", "role": "assistant", "text": "world"},
            ],
            "has_more": False,
        }

    async def steer(self, session_id: str, text: str, **kwargs: Any) -> dict[str, Any]:
        if self.fail_with is not None:
            raise self.fail_with
        return {"command_id": "cmd-1", "status": "queued"}

    async def stop(self, session_id: str, *, mode: str = "interrupt") -> dict[str, Any]:
        return {"status": "interrupted", "command_id": "cmd-stop"}

    async def delete_session(self, session_id: str) -> dict[str, Any]:
        return {"deleted": True, "session_id": session_id}


@pytest.fixture()
def bff_app(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, _FakeUploadClient, FastAPI]:
    fake = _FakeUploadClient()
    login = cf.CloudLogin(1, "fixture", "generation", "https://api.radienthq.com")
    monkeypatch.setattr(bff, "cloud_login", lambda: login)
    monkeypatch.setattr(cf.CloudLogin, "client", lambda self: fake)

    app = FastAPI()
    app.include_router(bff.router)
    app.dependency_overrides[require_desktop] = lambda: None
    tc = TestClient(app)
    return tc, fake, app


def test_refusal_run_limit_interpolates_limit_and_never_leaks_braces() -> None:
    exc = InsufficientCredit("server prose", code="run_limit", status=429, limit=4)
    resp = bff._refusal(exc)
    assert resp.status_code == 429
    err = json.loads(bytes(resp.body))["error"]
    assert "{limit}" not in err["message"]
    assert "4" in err["message"]
    assert err["limit"] == 4
    # Missing limit: number-free locked form, never `refusal.generic`.
    exc_no = InsufficientCredit("server prose", code="run_limit", status=429)
    err2 = json.loads(bytes(bff._refusal(exc_no).body))["error"]
    assert "{limit}" not in err2["message"]
    assert err2["message"] != CLOUD_COPY_EN["refusal.generic"]
    assert "active cloud sessions" in err2["message"]


def test_refusal_silent_mappings_are_non_200_with_safe_shape() -> None:
    for code, st in (("session_running", 409), ("session_deleting", 409)):
        exc = RemoteComputeError("internal raw", code=code, status=st)
        resp = bff._refusal(exc)
        assert resp.status_code >= 400 and resp.status_code != 200
        body = json.loads(bytes(resp.body))
        err = body["error"]
        assert "refusal_key" in err and err["refusal_key"].startswith("ui.chat.cloud_session.")
        assert "internal raw" not in json.dumps(body)
        assert err["silent"] is True


def test_refusal_login_images_retry_after_and_copy_consistency() -> None:
    r = bff._refusal(LoginRequired("need auth"))
    err = json.loads(bytes(r.body))["error"]
    assert r.status_code == 401 and err["refusal_key"] == "ui.chat.cloud_session.row.sign_in"
    ri = bff._refusal(InvalidRequest("img", code="cloud_images_unsupported", status=400))
    ei = json.loads(bytes(ri.body))["error"]
    assert ei["refusal_key"] == "ui.chat.cloud_session.images.unsupported"
    assert ei["message"] == CLOUD_COPY_EN["images.unsupported"]
    rr = bff._refusal(
        RemoteComputeError("busy", code="capacity_unavailable", status=503, retry_after=12.0)
    )
    assert json.loads(bytes(rr.body))["error"]["retry_after"] == 12.0
    assert rr.headers.get("retry-after") == "12"
    # Every mapping refusal_key has an entry in CLOUD_COPY_EN.
    from local_operator.remote_compute.cloud_tiers import cloud_refusal_mapping

    for sample in (
        ("run_limit", 429),
        ("session_running", 409),
        ("session_deleting", 409),
        ("images_unsupported", 400),
    ):
        m = cloud_refusal_mapping(sample[0], status=sample[1])
        assert m.refusal_key in CLOUD_COPY_EN or m.refusal_key == "images.unsupported"
    assert cloud_refusal_mapping("session_running", status=409).refusal_key in CLOUD_COPY_EN


def test_camel_case_create_and_patch_bodies_forward_new_fields(bff_app) -> None:
    tc, _fake, _ = bff_app
    c = bff.CreateCloudSessionBody.model_validate(
        {
            "computeMode": "fast",
            "idleTimeoutSeconds": 1800,
            "allowOnDemandFallback": False,
            "clientRequestId": "req-camel-1",
        }
    )
    assert c.compute_mode == "fast"
    assert c.idle_timeout_seconds == 1800
    assert c.allow_on_demand_fallback is False
    assert c.client_request_id == "req-camel-1"
    p = bff.PatchCloudSessionBody.model_validate(
        {"computeMode": "cheap", "idleTimeoutSeconds": 900, "allowOnDemandFallback": True}
    )
    assert p.compute_mode == "cheap" and p.allow_on_demand_fallback is True


@pytest.mark.asyncio
async def test_patch_cloud_session_forwards_fallback_and_operation(monkeypatch) -> None:
    fake = _FakeUploadClient()
    login = cf.CloudLogin(1, "fixture", "generation", "https://api.radienthq.com")
    monkeypatch.setattr(bff, "cloud_login", lambda: login)
    monkeypatch.setattr(cf.CloudLogin, "client", lambda self: fake)
    seen_ops: list[str | None] = []
    real_refusal = bff._refusal

    def _spy_refusal(exc: BaseException, *, operation: str | None = None, limit: Any = None):
        seen_ops.append(operation)
        return real_refusal(exc, operation=operation, limit=limit)

    monkeypatch.setattr(bff, "_refusal", _spy_refusal)
    ok = await bff.patch_cloud_session(
        "cloud:cs-1",
        bff.PatchCloudSessionBody(allow_on_demand_fallback=True, idle_timeout_seconds=1800),
    )
    assert ok.status_code == 200
    assert fake.patches[0][0] == "cs-1"
    assert fake.patches[0][1]["allow_on_demand_fallback"] is True
    fake.fail_with = RemoteComputeError("busy", code="capacity_unavailable", status=503)
    err = await bff.patch_cloud_session("cs-1", bff.PatchCloudSessionBody(compute_mode="fast"))
    assert err.status_code == 503 and seen_ops[-1] == "patch_compute_mode"


def test_upload_bff_json_multipart_and_negative_cases(bff_app) -> None:
    tc, fake, app = bff_app
    raw = b"hello cloud workspace"
    b64 = base64.b64encode(raw).decode("ascii")
    ok = tc.post(
        "/v1/desktop/cloud-sessions/cloud:cs-9/files/upload",
        json={"content_base64": b64},
    )
    assert ok.status_code == 200, ok.text
    body = ok.json()
    assert body["ok"] is True and body["size"] == len(raw) and len(body["sha256"]) == 64
    assert fake.uploads[-1][0] == "cs-9"

    # Multipart form upload
    okm = tc.post(
        "/v1/desktop/cloud-sessions/cs-9/files/upload",
        files={"file": ("note.txt", b"multipart body", "text/plain")},
    )
    assert okm.status_code == 200 and okm.json()["size"] == len(b"multipart body")

    # Invalid base64 -> 400
    r_bad64 = tc.post(
        "/v1/desktop/cloud-sessions/cs-9/files/upload",
        json={"content_base64": "not-valid-base64!!!"},
    )
    assert r_bad64.status_code == 400

    # Empty content_base64 -> 400
    r_empty = tc.post("/v1/desktop/cloud-sessions/cs-9/files/upload", json={"content_base64": ""})
    assert r_empty.status_code == 400

    # Traversal / absolute paths -> 400
    for bad_path in ("../escape.txt", "/etc/passwd", "C:\\evil.bin", "a/b/c/d/e/f.txt"):
        r_tr = tc.post(
            "/v1/desktop/cloud-sessions/cs-9/files/upload",
            json={"content_base64": b64, "path": bad_path},
        )
        assert r_tr.status_code == 400, (bad_path, r_tr.text)

    # >25 MiB decoded -> 413
    big = b"x" * (25 * 1024 * 1024 + 1024)
    r_big = tc.post(
        "/v1/desktop/cloud-sessions/cs-9/files/upload",
        json={"content_base64": base64.b64encode(big).decode("ascii")},
    )
    assert r_big.status_code == 413

    # Unauthenticated (no require_desktop override) is refused by gate -> 401/403, never 200
    plain = FastAPI()
    plain.include_router(bff.router)
    unauth = TestClient(plain, raise_server_exceptions=False).post(
        "/v1/desktop/cloud-sessions/cs-9/files/upload", json={"content_base64": b64}
    )
    assert unauth.status_code in (401, 403, 503)


def test_runner_upload_module_writes_only_under_uploads(tmp_path, monkeypatch) -> None:
    import asyncio

    from starlette.requests import Request

    from local_operator.remote_compute.upload import api_cloud_workspace_upload

    monkeypatch.setenv("LOP_CLOUD_WORKSPACE", str(tmp_path))
    payload = json.dumps(
        {"content_base64": base64.b64encode(b"data").decode(), "path": "uploads/sub/a.txt"}
    ).encode()

    async def _run(body: bytes):
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/cloud-workspace/upload",
            "headers": [(b"content-type", b"application/json")],
        }

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        return await api_cloud_workspace_upload(Request(scope, receive))

    resp = asyncio.run(_run(payload))
    assert resp.status_code == 200
    doc = json.loads(bytes(resp.body))
    assert doc["path"] == "uploads/sub/a.txt" and doc["size"] == 4 and len(doc["sha256"]) == 64
    assert (tmp_path / "uploads/sub/a.txt").read_bytes() == b"data"

    bad = asyncio.run(
        _run(
            json.dumps(
                {"content_base64": base64.b64encode(b"x").decode(), "path": "../../outside"}
            ).encode()
        )
    )
    assert bad.status_code == 400
    assert not (tmp_path.parent / "outside").exists()


@pytest.mark.asyncio
async def test_proxy_canonical_envelopes_match_real_response_models(monkeypatch) -> None:
    fake = _FakeUploadClient()
    login = cf.CloudLogin(1, "fixture", "generation", "https://api.radienthq.com")
    monkeypatch.setattr(bff, "cloud_login", lambda: login)
    monkeypatch.setattr(cf.CloudLogin, "client", lambda self: fake)
    snap = await bff.proxy_cloud_snapshot("cloud:cs-1")
    CRUDResponse[SessionSnapshot].model_validate(snap.model_dump())
    assert snap.result["type"] == "snapshot" and isinstance(snap.result["epoch"], str)
    assert snap.result["payload"]["history"]["entries"][0]["payload"]["role"] == "user"

    hp = await bff.proxy_cloud_history("cloud:cs-1", limit=50)
    CRUDResponse[HistoryPage].model_validate(hp.model_dump())
    assert hp.result["entries"][0]["id"] == "m1"

    pr = await bff.proxy_cloud_prompt("cloud:cs-1", "hello there")
    CRUDResponse[MessageAdmission].model_validate(pr.model_dump())
    assert pr.status == 200 and pr.result["status"] in ("admitted", "queued")

    ir = await bff.proxy_cloud_interrupt("cloud:cs-1")
    CRUDResponse[InterruptReceipt].model_validate(ir.model_dump())

    pn = await bff.proxy_cloud_pin("cloud:cs-1", True)
    CRUDResponse[PinState].model_validate(pn.model_dump())
    assert pn.result["pinned"] is True

    dl = await bff.proxy_cloud_delete("cloud:cs-1")
    CRUDResponse[DeletedSession].model_validate(dl.model_dump())
    assert dl.result["deleted"] is True


def test_bare_cloud_session_id_invalid_raises_typed_400() -> None:
    with pytest.raises(RemoteComputeError) as ei:
        cf.bare_cloud_session_id("cloud:")
    assert ei.value.status == 400


def test_cloud_history_entries_fallback_shapes_and_dedupe() -> None:
    # messages wins over messages_tail
    p1 = {
        "messages": [{"id": "a", "role": "user", "text": "first"}],
        "messages_tail": [{"id": "b", "role": "assistant", "text": "second"}],
    }
    e1 = cf.cloud_history_entries(p1)
    assert len(e1) == 1 and e1[0]["id"] == "a"
    # messages_tail fallback + id dedupe
    p2 = {
        "messages_tail": [
            {"id": "x", "role": "assistant", "content": [{"type": "text", "text": "hi"}]},
            {"id": "x", "role": "assistant", "text": "hi duplicate"},
            {"id": "y", "role": "system", "text": "sys"},
        ]
    }
    e2 = cf.cloud_history_entries(p2)
    assert [x["id"] for x in e2] == ["x", "y"]
    # events[].data.messages_tail fallback
    p3 = {
        "events": [
            {
                "type": "projection",
                "data": {"messages_tail": [{"id": "z", "role": "assistant", "text": "from ev"}]},
            }
        ]
    }
    e3 = cf.cloud_history_entries(p3)
    assert len(e3) == 1 and e3[0]["text"] == "from ev"


@pytest.mark.asyncio
async def test_facade_poll_dedupes_by_stable_id_no_duplicate_assistant_snapshots() -> None:

    class _C:
        async def history(self, sid: str, *, limit: int = 200):
            return {
                "messages": [
                    {"id": "m1", "role": "user", "text": "u1"},
                    {"id": "m2", "role": "assistant", "text": "a1"},
                ]
            }

    fac = cf.CloudSessionFacade("cloud:cs-dedup", client=cast("CloudComputeClient", _C()))
    emitted: list[str] = []
    fac._emit_assistant_snapshot = lambda m: emitted.append(m.text)  # type: ignore[method-assign]
    await fac._poll_mirror_once()
    await fac._poll_mirror_once()
    assert len(emitted) == 1 and emitted[0] == "a1"
    assert len(fac.history()) == 2


class _FakeControl:
    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def post(self, ep: str, body: dict[str, Any], timeout: float = 10.0):
        self.calls.append((ep, body))
        return self.status, {}, None

    async def aclose(self) -> None:
        pass


@pytest.mark.asyncio
async def test_runner_post_sync_wire_contract_and_mirror_commit_only_on_2xx(tmp_path) -> None:
    ctl = _FakeControl(status=200)
    sup = runner_mod.CloudRunnerSupervisor(
        workspace_root=tmp_path / "ws",
        config_dir=tmp_path / "cfg",
        control=cast("RunnerControlClient", ctl),
        start_servers=False,
    )
    sup.state.cloud_session_id = "cs-sync"
    sup.state.daemon_session_id = "abcdef012345"
    big_tail = [{"id": f"m{i}", "role": "assistant", "text": "y" * 4000} for i in range(60)]
    st = await sup._post_sync(
        {
            "cloud_session_id": "cs-sync",
            "active_generation": 2,
            "daemon_session_id": None,
            "title": None,
            "last_mirror_cursor": "1712345678901",  # daemon string cursor must become int
            "session_transcript_head_cursor": 1712345678902,
            "messages": [{"bad": "not canonical"}],
            "unexpected_field": 1,
            "messages_tail": big_tail,
        }
    )
    assert st == 200
    ep, sent = ctl.calls[-1]
    assert ep == "sync"
    encoded_len = len(json.dumps(sent).encode("utf-8"))
    assert encoded_len <= 480 * 1024
    assert "unexpected_field" not in sent
    assert "active_generation" in sent
    assert isinstance(sent["last_mirror_cursor"], int)
    # Now force genuine >480 KiB messages_tail so suffix binary-search trimming engages.
    big_tail2 = [{"id": f"m{i}", "role": "assistant", "text": "z" * 6000} for i in range(200)]
    st2 = await sup._post_sync(
        {
            "status": "running",
            "active_generation": 2,
            "messages_tail": big_tail2,
            "unexpected_field": 1,
        }
    )
    assert st2 == 200
    _ep_b, sent2 = ctl.calls[-1]
    assert len(json.dumps(sent2).encode("utf-8")) <= 480 * 1024
    assert 0 < len(sent2["messages_tail"]) < len(big_tail2)
    assert sent2["messages_tail"] == big_tail2[-len(sent2["messages_tail"]) :]
    assert "unexpected_field" not in sent2

    # Passive turn mirror omits `status` and sets mirror_committed only on 2xx.
    class _LB:
        async def get(self, *a: Any, **k: Any):
            class _R:
                status_code = 200

                def json(self):
                    return {"messages": [{"role": "assistant", "text": "hi"}]}

            return _R()

    sup._loopback_client = _LB()  # type: ignore[assignment]
    sup._external_loopback = True
    sup.state.mirror_committed = False
    ok = await sup._post_turn_mirror()
    assert ok is True and sup.state.mirror_committed is True
    _ep2, mbody = ctl.calls[-1]
    assert "status" not in mbody and "messages_tail" in mbody and "messages" not in mbody
    assert isinstance(mbody["last_mirror_cursor"], int) and isinstance(mbody["head_cursor"], int)

    ctl.status = 500
    ok2 = await sup._post_turn_mirror()
    assert ok2 is False and sup.state.mirror_committed is False


def test_stream_epoch_tracker_replay_vs_gap_and_decode_kind() -> None:
    from local_operator.remote_compute.cloud_client import CloudStreamGap

    t = StreamEpochTracker()
    ev0 = _decode_sse_block(["event: message", 'data: {"type":"snapshot","epoch":42,"version":1}'])
    assert ev0 is not None and t.accept(ev0) == "snapshot"
    assert t.epoch == "42"
    ev1 = _decode_sse_block(
        ["event: message", 'data: {"epoch":42,"version":2,"type":"projection"}']
    )
    assert ev1 is not None and ev1.data.get("type") == "projection"
    assert t.accept(ev1) == "apply"
    # Replay/duplicate `version <= last_version` is stale (not a gap)
    assert t.accept(ev1) == "stale"
    ev3 = _decode_sse_block(['data: {"epoch":42,"version":4,"type":"projection"}'])
    assert ev3 is not None
    with pytest.raises(CloudStreamGap):
        t.accept(ev3)


def test_repo_clone_url_validation_and_real_local_git_clone(tmp_path, monkeypatch) -> None:
    # URL allowlist
    for good, canon in (
        (
            "https://github.com/radient-ml/agent-server.git",
            "https://github.com/radient-ml/agent-server.git",
        ),
        ("owner/repo", "https://github.com/owner/repo.git"),
    ):
        assert runner_mod.validate_repo_clone_url(good) == canon
    for bad in (
        "http://github.com/a/b",
        "https://gitlab.com/a/b",
        "https://github.com.evil.com/a/b",
        "https://user@github.com/a/b",
        "https://github.com/a/b?x=1",
        "file:///etc/passwd",
        "https://127.0.0.1/a/b",
        "-u",
    ):
        with pytest.raises(runner_mod.RunnerBootError):
            runner_mod.validate_repo_clone_url(bad)

    # Real local bare fixture repo; validator stubbed to accept the local source path.
    src_repo = tmp_path / "seed"
    src_repo.mkdir()
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }
    for cmd in (
        ["git", "init", "-b", "main"],
        ["git", "checkout", "-b", "feature-branch"],
    ):
        subprocess.run(cmd, cwd=str(src_repo), env=env, check=True, capture_output=True)
    (src_repo / "README.md").write_text("cloud repo fixture\n")
    subprocess.run(
        ["git", "add", "README.md"], cwd=str(src_repo), env=env, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=str(src_repo), env=env, check=True, capture_output=True
    )
    bare = tmp_path / "fixture-repo.git"
    subprocess.run(
        ["git", "clone", "--bare", str(src_repo), str(bare)],
        env=env,
        check=True,
        capture_output=True,
    )

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("LOP_RUN_TOKEN", "should-not-leak-to-git")

    seen_envs: list[dict[str, str]] = []
    real_run = subprocess.run

    def _spy_git(*args: Any, **kwargs: Any):
        seen_envs.append(dict(kwargs.get("env") or {}))
        return real_run(*args, **kwargs)

    import subprocess as _sp

    monkeypatch.setattr(_sp, "run", _spy_git)
    try:
        target = runner_mod.clone_repository_into_workspace(
            "https://github.com/owner/fixture-repo",
            "",
            ws,
            url_validator=lambda _u: str(bare),
        )
        assert target == ws / "fixture-repo"
        assert (target / "README.md").read_text() == "cloud repo fixture\n"
        # Idempotent on wake: existing user work in repo dir is never wiped.
        (target / "keep_uncommitted.txt").write_text("user edit")
        again = runner_mod.clone_repository_into_workspace(
            "https://github.com/owner/fixture-repo",
            "",
            ws,
            url_validator=lambda _u: str(bare),
        )
        assert again == target
        assert (target / "keep_uncommitted.txt").read_text() == "user edit"
        for e in seen_envs:
            assert "LOP_RUN_TOKEN" not in e and "RADIENT_API_KEY" not in e
            assert e.get("GIT_TERMINAL_PROMPT") == "0"
    finally:
        monkeypatch.setattr(_sp, "run", real_run)


def test_picker_search_and_listing_render_clean_cloud_labels() -> None:
    from local_operator.session.session_search import name_or_id_hit
    from local_operator.tui.widgets.session_picker import render_rows

    row = cf.cloud_summary_to_session_row(
        {
            "session_id": "abcdef123456",
            "title": "Weather research",
            "status": "running",
            "compute_mode": "fast",
            "turn_running": False,
        }
    )
    assert row.id == "cloud:abcdef123456" and row.locality == "cloud"
    assert name_or_id_hit(row, "radient cloud")
    rows = render_rows([row], 0, 100, 1700000000.0)
    painted = "\n".join(r.plain for r in rows)
    assert "abcdef123456" not in painted
    assert "Weather research" in painted

    s = CloudSessionSummary.from_dict(
        {
            "session_id": "cs1",
            "title": "Demo cloud",
            "status": "capacity_unavailable",
            "compute_mode": "cheap",
            "last_activity_at": 1700000000,
        }
    )
    text = tui_cloud_listing_summary([s])
    assert "cloud:cs1" in text
    assert "capacity_unavailable" not in text and "Asleep" not in text
    assert "Unavailable right now" in tui_cloud_listing_summary([s])
    assert "capacity_unavailable" not in tui_cloud_listing_summary([s])
    assert cloud_status_label("provisioning") == "Starting…"
    assert cloud_status_label("hibernated") == "Asleep"


def _cloud_param_routes() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for r in bff.router.routes:
        path = getattr(r, "path", "")
        if "{session_id}" not in path:
            continue
        u = path.replace("{session_id}", "cloud:")
        for m in sorted(getattr(r, "methods", set()) or {"GET"}):
            if m in {"GET", "POST", "PATCH", "PUT", "DELETE"}:
                out.append((m, u))
    return sorted(set(out))


@pytest.mark.parametrize("method,url", _cloud_param_routes())
def test_all_bff_routes_return_400_not_500_on_bare_cloud_prefix(
    bff_app, method: str, url: str
) -> None:
    tc, _fake, _app = bff_app
    body = {
        "content_base64": base64.b64encode(b"x").decode(),
        "text": "hi",
        "title": "x",
        "prompt": "hi",
    }
    r = tc.request(method, url, json=body if method != "GET" else None)
    assert r.status_code in (400, 422), f"{method} {url} -> {r.status_code} {r.text[:200]}"
