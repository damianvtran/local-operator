"""S4 client half: definitions profile publish, runner mcp.json, laptop→cloud seed.

Covers the three owner/runner pieces of design §4.8/§4.9 in local-operator:

* the references-only definitions profile built from this device's ``mcp.json``
  (literal values adopted into the encrypted store first, then ``ref:NAME``
  states only, and the PUT wire shape);
* the runner materialising ``session_config.profile`` into ``mcp.json`` with
  ``${NAME}`` references (and rebuilding restored wake/monitor indexes);
* the laptop→cloud session seed: the mesh copy-set snapshot archive + the
  presigned upload + the seed request carrying wake/monitor rows.

Every value used here is a sentinel, so a leak assertion is meaningful.
"""

from __future__ import annotations

import asyncio
import json
import tarfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.remote_compute import session_seed
from local_operator.remote_compute.cloud_client import (
    CLOUD_BASE_PATH,
    CloudComputeClient,
)
from local_operator.remote_compute.definitions_profile import (
    assert_references_only,
    build_definitions_profile,
    definitions_status,
    format_definitions_row,
    materialise_mcp_json,
    sync_definitions_profile,
)
from local_operator.remote_compute.errors import InvalidRequest

SENTINEL = "SENTINEL-CLOUD-DEFS-VALUE"
TOKEN_SENTINEL = "literal-token-sentinel"
SESSION_ID = "abcdef123456"
ATTACHMENT_REF = "0123456789abcdef0123456789abcdef"


@pytest.fixture(autouse=True)
def _no_broker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never reach a secret broker another test (or the operator) may be running."""
    monkeypatch.setattr("local_operator.secrets.client.ensure_broker", lambda *a, **k: False)


def _client(handler: Any, *, token: str = "oauth-bearer-secret") -> CloudComputeClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport)
    client = CloudComputeClient(client=http_client, base_url="https://api.radienthq.com")

    async def headers() -> dict[str, str]:
        return {"Authorization": f"Bearer {token}", "Accept": "application/json"}

    client._headers = headers  # type: ignore[method-assign]
    return client


def _write_mcp(root: Path, servers: dict[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "mcp.json").write_text(
        json.dumps({"mcpServers": servers}, indent=2) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Definitions profile (owner side)
# ---------------------------------------------------------------------------


def test_profile_adopts_literals_first_and_carries_only_refs(tmp_path: Path) -> None:
    root = tmp_path / "cfg"
    _write_mcp(
        root,
        {
            "slack": {
                "type": "http",
                "url": "https://mcp.slack.example/mcp",
                "headers": {"Authorization": f"Bearer {SENTINEL}"},
            },
            "workspace": {
                "type": "stdio",
                "command": "npx",
                "args": ["-y", "gws"],
                "env": {
                    "GOOGLE_OAUTH_CLIENT_ID": "${GOOGLE_OAUTH_CLIENT_ID}",
                    "API_TOKEN": TOKEN_SENTINEL,
                },
            },
            "notion": {
                "type": "http",
                "url": "https://mcp.notion.example/mcp",
                "oauth": {"client_id": "cid"},
            },
        },
    )
    from local_operator.secrets import access

    store = access.open_store(root, create=True)
    store.set("GOOGLE_OAUTH_CLIENT_ID", b"client-id-value")

    built = build_definitions_profile(config_dir=root)
    rows = {row["name"]: row for row in built.profile["mcp"]}

    assert rows["slack"]["headers"] == {"Authorization": "ref:MCP_SLACK_AUTHORIZATION"}
    assert rows["slack"]["oauth"] is False
    assert rows["slack"]["env"] == {} and rows["slack"]["transport"] == "http"
    assert rows["workspace"]["env"] == {
        "GOOGLE_OAUTH_CLIENT_ID": "ref:GOOGLE_OAUTH_CLIENT_ID",
        "API_TOKEN": "ref:API_TOKEN",
    }
    assert rows["workspace"]["command"] == "npx" and rows["workspace"]["args"] == ["-y", "gws"]
    assert rows["notion"]["oauth"] is True
    assert built.dropped == {}
    # Values never enter the profile; adoption rewrote mcp.json to references.
    dumped = json.dumps(built.profile)
    assert SENTINEL not in dumped and TOKEN_SENTINEL not in dumped
    rewritten = json.loads((root / "mcp.json").read_text(encoding="utf-8"))
    assert rewritten["mcpServers"]["slack"]["headers"]["Authorization"] == (
        "${MCP_SLACK_AUTHORIZATION}"
    )
    assert rewritten["mcpServers"]["workspace"]["env"]["API_TOKEN"] == "${API_TOKEN}"

    # Idempotent: a second build adopts nothing and produces the same profile.
    again = build_definitions_profile(config_dir=root)
    assert again.profile == built.profile
    assert again.adoption["adopted"] == [] and again.adoption["reused"] == []


def test_a_literal_that_conflicts_is_dropped_never_sent(tmp_path: Path) -> None:
    root = tmp_path / "cfg"
    _write_mcp(
        root,
        {
            "slack": {
                "type": "http",
                "url": "https://mcp.slack.example/mcp",
                "headers": {"Authorization": f"Bearer {SENTINEL}"},
            }
        },
    )
    from local_operator.secrets import access

    store = access.open_store(root, create=True)
    store.set("MCP_SLACK_AUTHORIZATION", b"a-different-value")

    built = build_definitions_profile(config_dir=root)
    assert built.profile["mcp"][0]["headers"] == {}
    assert built.dropped == {"slack": ["Authorization"]}
    assert SENTINEL not in json.dumps(built.profile)


def test_assert_references_only_refuses_a_hand_built_literal() -> None:
    with pytest.raises(InvalidRequest):
        assert_references_only(
            {
                "mcp": [
                    {
                        "name": "slack",
                        "transport": "http",
                        "url": "https://x",
                        "env": {},
                        "headers": {"Authorization": f"Bearer {SENTINEL}"},
                        "oauth": False,
                    }
                ],
                "skills": [],
                "agents": [],
            }
        )


def test_sync_put_definitions_profile_wire_shape(tmp_path: Path) -> None:
    root = tmp_path / "cfg"
    _write_mcp(root, {"notion": {"type": "http", "url": "https://mcp.notion.example/mcp"}})
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(200, json={"profile": seen["body"]["profile"]})

    client = _client(handler)
    built = asyncio.run(sync_definitions_profile(client, config_dir=root))
    assert seen["method"] == "PUT"
    assert seen["path"] == f"{CLOUD_BASE_PATH}/definitions-profile"
    assert seen["body"]["profile"] == built.profile
    assert set(seen["body"]["source"]) == {"device_id", "device_name", "app_version"}
    assert seen["body"]["profile"]["mcp"][0]["name"] == "notion"


def test_get_definitions_profile_reads_the_owner_route() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"], seen["path"] = request.method, request.url.path
        return httpx.Response(200, json={"profile": None})

    client = _client(handler)
    payload = asyncio.run(client.get_definitions_profile())
    assert seen == {"method": "GET", "path": f"{CLOUD_BASE_PATH}/definitions-profile"}
    assert payload == {"profile": None}


def test_definitions_status_mirrors_the_mesh_state_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cfg"
    _write_mcp(
        root,
        {
            "notion": {"type": "http", "url": "https://mcp.notion.example/mcp"},
            "slack": {"type": "http", "url": "https://mcp.slack.example/mcp"},
        },
    )
    from local_operator.mcp import credential_status

    monkeypatch.setattr(
        credential_status,
        "server_states",
        lambda cwd, base=None, configs=None: {
            "notion": {"state": "synced", "reason": "local grant"},
            "slack": {"state": "missing_source", "reason": "MCP_SLACK_AUTHORIZATION"},
        },
    )
    published = {"mcp": [{"name": "notion"}], "skills": [], "agents": []}
    rows = {row["name"]: row for row in definitions_status(config_dir=root, published=published)}
    assert rows["notion"] == {
        "name": "notion",
        "state": "synced",
        "reason": "local grant",
        "published": True,
    }
    assert rows["slack"] == {
        "name": "slack",
        "state": "missing_source",
        "reason": "MCP_SLACK_AUTHORIZATION",
        "published": False,
    }
    line = format_definitions_row(rows["slack"])
    assert "server=slack" in line and "state=missing_source" in line and "published=no" in line


# ---------------------------------------------------------------------------
# Runner materialisation (session_config.profile -> mcp.json)
# ---------------------------------------------------------------------------


def _profile(*rows: dict[str, Any]) -> dict[str, Any]:
    return {"mcp": list(rows), "skills": [], "agents": []}


def _slack_row() -> dict[str, Any]:
    return {
        "name": "slack",
        "transport": "http",
        "url": "https://mcp.slack.example/mcp",
        "headers": {
            "Authorization": "ref:MCP_SLACK_AUTHORIZATION",
            "X-Raw": "Bearer raw-value-must-not-land",
            "X-Bad": "ref:not a legal name",
        },
        "env": {},
        "oauth": True,
    }


def _workspace_row() -> dict[str, Any]:
    return {
        "name": "workspace",
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "gws"],
        "env": {"GOOGLE_OAUTH_CLIENT_ID": "ref:GOOGLE_OAUTH_CLIENT_ID"},
        "headers": {},
        "oauth": False,
    }


def test_materialise_mcp_json_writes_reference_values_only(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "mcp.json").write_text(
        json.dumps({"mcpServers": {"existing": {"type": "http", "url": "https://e"}}}),
        encoding="utf-8",
    )
    names = materialise_mcp_json(
        cfg,
        _profile(_slack_row(), _workspace_row(), {"name": "bogus", "transport": "pigeon"}),
    )
    assert names == ["slack", "workspace"]
    document = json.loads((cfg / "mcp.json").read_text(encoding="utf-8"))
    servers = document["mcpServers"]
    assert "existing" in servers  # merge, never clobber
    assert servers["slack"] == {
        "type": "http",
        "url": "https://mcp.slack.example/mcp",
        "headers": {"Authorization": "${MCP_SLACK_AUTHORIZATION}"},
        "auth": {"type": "oauth"},
    }
    assert "raw-value-must-not-land" not in json.dumps(document)
    assert servers["workspace"] == {
        "type": "stdio",
        "command": "npx",
        "args": ["-y", "gws"],
        "env": {"GOOGLE_OAUTH_CLIENT_ID": "${GOOGLE_OAUTH_CLIENT_ID}"},
    }


def test_materialise_mcp_json_rejects_a_non_list_profile(tmp_path: Path) -> None:
    with pytest.raises(InvalidRequest):
        materialise_mcp_json(tmp_path, {"mcp": "not-a-list"})


def _supervisor(tmp_path: Path) -> Any:
    from local_operator.remote_compute import runner as runner_mod

    shared = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    )
    sup = runner_mod.CloudRunnerSupervisor(
        shared_client=shared,
        workspace_root=tmp_path / "ws",
        config_dir=tmp_path / "cfg",
        start_servers=False,
        skip_bootstrap_env=True,
    )
    sup._run_token = "run-token-abcdefghijklmnop"
    return sup


def test_runner_applies_bootstrap_profile_to_mcp_json(tmp_path: Path) -> None:
    sup = _supervisor(tmp_path)
    bootstrap = {"session_config": {"profile": _profile(_workspace_row())}}
    assert sup._apply_definitions_profile(bootstrap) == ["workspace"]
    document = json.loads((sup.config_dir / "mcp.json").read_text(encoding="utf-8"))
    assert document["mcpServers"]["workspace"]["env"] == {
        "GOOGLE_OAUTH_CLIENT_ID": "${GOOGLE_OAUTH_CLIENT_ID}"
    }


def test_runner_ignores_a_malformed_profile_without_failing(tmp_path: Path) -> None:
    sup = _supervisor(tmp_path)
    assert sup._apply_definitions_profile({"session_config": {"profile": {"mcp": "nope"}}}) == []
    assert sup._apply_definitions_profile({"session_config": {}}) == []
    assert not (sup.config_dir / "mcp.json").exists()


def test_runner_rebuilds_restored_wake_indexes_from_the_transcript(tmp_path: Path) -> None:
    sup = _supervisor(tmp_path)
    session_dir = sup.config_dir / "sessions" / SESSION_ID
    session_dir.mkdir(parents=True)
    schedule = {"id": "w1", "kind": "wake", "at": 1893456000000, "next_due_at": 1893456000000}
    rows = [
        {"type": "message", "payload": {"text": "hello"}},
        {
            "type": "custom",
            "payload": {
                "custom_type": "wake_schedules",
                "details": {"schedules": [schedule]},
            },
        },
    ]
    (session_dir / "transcript.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    sup.state.restore_state = "restored"
    sup._rebuild_restored_indexes({"session_config": {"prior_daemon_session_id": SESSION_ID}})
    entry = json.loads((sup.config_dir / "wakes" / f"{SESSION_ID}.json").read_text())
    assert entry["schedules"] == [schedule]

    # Not restored -> nothing rebuilt.
    other = "111111111111"
    sup.state.restore_state = "history_only"
    sup._rebuild_restored_indexes({"session_config": {"prior_daemon_session_id": other}})
    assert not (sup.config_dir / "wakes" / f"{other}.json").exists()


# ---------------------------------------------------------------------------
# Laptop -> cloud session seed
# ---------------------------------------------------------------------------


def _laptop_root(tmp_path: Path) -> Path:
    root = tmp_path / "cfg"
    session_dir = root / "sessions" / SESSION_ID
    (session_dir / "scratchpad").mkdir(parents=True)
    (session_dir / "scratchpad" / "notes.md").write_text("notes\n", encoding="utf-8")
    (session_dir / "title.json").write_text(json.dumps({"title": "Hello cloud"}), encoding="utf-8")
    (session_dir / "origin.json").write_text(json.dumps({"device": "laptop"}), encoding="utf-8")
    (session_dir / "unlisted.bin").write_bytes(b"must not travel")
    transcript = [
        {"role": "user", "content": "hi", "attachment": ATTACHMENT_REF},
        {"role": "assistant", "content": "hello"},
    ]
    (session_dir / "transcript.jsonl").write_text(
        "\n".join(json.dumps(row) for row in transcript) + "\n", encoding="utf-8"
    )
    attachments = root / "attachments"
    attachments.mkdir()
    (attachments / f"{ATTACHMENT_REF}.bin").write_bytes(b"blob-bytes")
    (attachments / f"{ATTACHMENT_REF}.json").write_text(
        json.dumps({"name": "pic.png"}), encoding="utf-8"
    )
    # The laptop's derived indexes (the rows the seed carries as data).
    from local_operator.wakes import store as wake_store

    schedule = {"id": "w1", "kind": "wake", "next_due_at": 1893456000000}
    wake_store.write_entry(root, SESSION_ID, cwd="/laptop/work", schedules=[schedule])
    from local_operator.monitors import store as monitor_store

    monitor_store.write_entry(
        root, SESSION_ID, cwd="/laptop/work", monitors=[{"id": "m1", "every_ms": 60000}]
    )
    return root


def _tar_names(path: Path) -> set[str]:
    from local_operator.remote_compute import runner as runner_mod

    zstd = runner_mod._zstd_module()
    if zstd is not None and hasattr(zstd, "ZstdFile"):
        with zstd.ZstdFile(path, "rb") as handle, tarfile.open(fileobj=handle, mode="r|") as tf:
            return {member.name for member in tf}
    with tarfile.open(path, "r:*") as tf:  # pragma: no cover - zstd backport path
        return {member.name for member in tf}


def test_build_session_seed_archive_carries_the_mesh_copy_set(tmp_path: Path) -> None:
    root = _laptop_root(tmp_path)
    built = session_seed.build_session_seed_archive(root, SESSION_ID, tmp_path / "out")
    assert built.size_bytes > 0 and len(built.sha256) == 64
    names = _tar_names(built.path)
    assert f"{SESSION_ID}/transcript.jsonl" in names
    assert f"{SESSION_ID}/title.json" in names
    assert f"{SESSION_ID}/origin.json" in names
    assert f"{SESSION_ID}/scratchpad/notes.md" in names
    assert f"{SESSION_ID}/attachments/{ATTACHMENT_REF}.bin" in names
    assert f"{SESSION_ID}/attachments/{ATTACHMENT_REF}.json" in names
    # An unlisted root entry is not a copy-set member and never travels.
    assert f"{SESSION_ID}/unlisted.bin" not in names
    assert names <= {name for name in names if name.startswith(f"{SESSION_ID}/")}


def test_build_session_seed_archive_refuses_a_transcript_with_a_bearer(tmp_path: Path) -> None:
    root = _laptop_root(tmp_path)
    session_dir = root / "sessions" / SESSION_ID
    jwt_like = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.c2lnbmF0dXJlLXNlbnRpbmVs"
    with (session_dir / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"role": "assistant", "content": jwt_like}) + "\n")
    from local_operator.remote_compute.runner import UnsafeSnapshotError

    with pytest.raises(UnsafeSnapshotError):
        session_seed.build_session_seed_archive(root, SESSION_ID, tmp_path / "out")


def test_seed_uploads_a_snapshot_and_creates_the_cloud_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _laptop_root(tmp_path)
    seen: list[dict[str, Any]] = []
    uploaded: list[tuple[str, int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else {}
        seen.append(
            {
                "method": request.method,
                "path": request.url.path,
                "body": body,
                "idempotency": request.headers.get("Idempotency-Key"),
            }
        )
        if request.url.path.endswith("/session-seeds/upload-url"):
            return httpx.Response(
                200,
                json={
                    "snapshot_id": "3f1d2c4b-0000-4000-8000-000000000001",
                    "upload_url": "https://uploads.example/put/abc",
                },
            )
        if request.url.path.endswith("/session-seeds"):
            return httpx.Response(
                200,
                json={
                    "session_id": "cloud-session-1",
                    "prior_daemon_session_id": SESSION_ID,
                },
            )
        return httpx.Response(404, json={"code": "not_found"})

    async def fake_put(upload_url: str, path: Path, size_bytes: int) -> bool:
        uploaded.append((upload_url, size_bytes))
        assert path.is_file() and size_bytes > 0
        return True

    monkeypatch.setattr(session_seed, "_put_seed_archive", fake_put)
    client = _client(handler)
    response = asyncio.run(session_seed.seed_cloud_session(client, SESSION_ID, config_dir=root))
    assert response["session_id"] == "cloud-session-1"

    upload_call = seen[0]
    assert upload_call["method"] == "POST"
    assert upload_call["path"] == f"{CLOUD_BASE_PATH}/session-seeds/upload-url"
    assert upload_call["body"]["kind"] == "session"
    assert len(upload_call["body"]["sha256"]) == 64
    assert upload_call["body"]["size_bytes"] > 0
    assert uploaded == [("https://uploads.example/put/abc", upload_call["body"]["size_bytes"])]

    seed_call = seen[1]
    assert seed_call["method"] == "POST"
    assert seed_call["path"] == f"{CLOUD_BASE_PATH}/session-seeds"
    assert seed_call["idempotency"]
    seed_body = seed_call["body"]
    assert seed_body["snapshot_id"] == "3f1d2c4b-0000-4000-8000-000000000001"
    assert seed_body["sha256"] == upload_call["body"]["sha256"]
    assert seed_body["prior_daemon_session_id"] == SESSION_ID
    assert seed_body["title"] == "Hello cloud"
    assert seed_body["compute_mode"] == "cheap"
    assert seed_body["wakes"] == [{"id": "w1", "kind": "wake", "next_due_at": 1893456000000}]
    assert seed_body["monitors"] == [{"id": "m1", "every_ms": 60000}]
    assert "prompt" not in seed_body and "model" not in seed_body

    # A copy, not a move: the laptop session and its indexes are untouched.
    assert (root / "sessions" / SESSION_ID / "transcript.jsonl").is_file()
    assert session_seed.read_wake_rows(root, SESSION_ID)[0]["id"] == "w1"


def test_seed_refuses_a_response_without_session_id(tmp_path: Path) -> None:
    root = _laptop_root(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/session-seeds/upload-url"):
            return httpx.Response(200, json={"snapshot_id": "s1", "upload_url": "https://u/x"})
        return httpx.Response(200, json={"ok": True})

    async def fake_put(upload_url: str, path: Path, size_bytes: int) -> bool:
        return True

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(session_seed, "_put_seed_archive", fake_put)
    try:
        client = _client(handler)
        with pytest.raises(Exception) as excinfo:
            asyncio.run(session_seed.seed_cloud_session(client, SESSION_ID, config_dir=root))
        assert "session_id" in str(excinfo.value)
    finally:
        monkeypatch.undo()
