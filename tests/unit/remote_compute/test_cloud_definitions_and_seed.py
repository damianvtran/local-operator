"""S4 client half against the agent-server S4 routes: definitions profile,
runner mcp.json materialisation, laptop→cloud session seed.

Covers the three owner/runner pieces of design §4.8/§4.9 in local-operator,
using the server's real shapes (agent-server docs/REMOTE_COMPUTE_CREDENTIAL_LEASE.md):

* the references-only definitions profile built from this device's ``mcp.json``
  (literal values adopted into the encrypted store first, ``ref:NAME`` entries
  only, URL-based MCP servers only) and the ``PUT/GET /credential-profile``
  wire shape;
* the runner materialising ``session_config.profile`` into ``mcp.json`` with
  ``${NAME}`` references and seeding/rebuilding its wake/monitor indexes from
  ``session_config.seed`` / the restored transcript;
* the laptop→cloud seed: ``POST /sessions/seed`` → PUT archive to the presigned
  URL → ``POST /sessions/:sid/seed/complete``.

Every value used here is a sentinel, so a leak assertion is meaningful.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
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
    is_published_profile,
    materialise_mcp_json,
    sync_definitions_profile,
)
from local_operator.remote_compute.errors import InvalidRequest, RemoteComputeError

SENTINEL = "SENTINEL-CLOUD-DEFS-VALUE"
SESSION_ID = "abcdef123456"
ATTACHMENT_REF = "0123456789abcdef0123456789abcdef"
SNAPSHOT_ID = "3f1d2c4b-0000-4000-8000-000000000001"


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
                "env": {"GOOGLE_OAUTH_CLIENT_ID": "${GOOGLE_OAUTH_CLIENT_ID}"},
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

    # URL-based MCP servers only: the stdio server has no URL to carry.
    assert set(rows) == {"slack", "notion"}
    assert any(s["kind"] == "mcp" and s["name"] == "workspace" for s in built.skipped)
    assert {item["reason"] for item in built.skipped if item["name"] == "workspace"} == {"stdio"}

    assert rows["slack"] == {
        "name": "slack",
        "url": "https://mcp.slack.example/mcp",
        "env": [],
        "headers": ["ref:MCP_SLACK_AUTHORIZATION"],
        "oauth": False,
    }
    assert rows["notion"]["oauth"] is True and rows["notion"]["headers"] == []
    assert built.dropped == {}
    assert SENTINEL not in json.dumps(built.profile)
    rewritten = json.loads((root / "mcp.json").read_text())
    assert rewritten["mcpServers"]["slack"]["headers"]["Authorization"] == (
        "${MCP_SLACK_AUTHORIZATION}"
    )

    # Idempotent: a second build adopts nothing and yields the same profile.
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
    store.set("MCP_SLACK_AUTHORIZATION", b"different-value")

    built = build_definitions_profile(config_dir=root)
    assert built.profile["mcp"][0]["headers"] == []
    assert built.dropped == {"slack": ["Authorization"]}
    assert SENTINEL not in json.dumps(built.profile)


def test_assert_references_only_refuses_a_hand_built_literal() -> None:
    literal = {
        "mcp": [
            {
                "name": "slack",
                "url": "https://mcp.slack.example/mcp",
                "env": [],
                "headers": [f"Bearer {SENTINEL}"],
                "oauth": False,
            }
        ],
        "skills": [],
        "agents": [],
    }
    with pytest.raises(InvalidRequest):
        assert_references_only(literal)


def test_assert_references_only_refuses_a_non_https_url() -> None:
    bad = {
        "mcp": [
            {
                "name": "slack",
                "url": "http://mcp.slack.example/mcp",
                "env": [],
                "headers": [],
                "oauth": False,
            }
        ],
        "skills": [],
        "agents": [],
    }
    with pytest.raises(InvalidRequest):
        assert_references_only(bad)


def test_sync_put_credential_profile_wire_shape(tmp_path: Path) -> None:
    root = tmp_path / "cfg"
    _write_mcp(
        root,
        {
            "notion": {
                "type": "http",
                "url": "https://mcp.notion.example/mcp",
                "headers": {"Authorization": "${MCP_NOTION_AUTHORIZATION}"},
            }
        },
    )
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={**seen["body"], "updated_at": "2026-12-31T12:00:00Z"},
        )

    client = _client(handler)
    built = asyncio.run(sync_definitions_profile(client, config_dir=root))
    assert seen["method"] == "PUT"
    assert seen["path"] == f"{CLOUD_BASE_PATH}/credential-profile"
    # The body is the profile object itself (strict decode: no envelope, no source).
    assert seen["body"] == built.profile
    assert set(seen["body"]) == {"mcp", "skills", "agents"}
    row = seen["body"]["mcp"][0]
    assert row == {
        "name": "notion",
        "url": "https://mcp.notion.example/mcp",
        "env": [],
        "headers": ["ref:MCP_NOTION_AUTHORIZATION"],
        "oauth": False,
    }


def test_get_credential_profile_empty_and_dark_lease_service() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == f"{CLOUD_BASE_PATH}/credential-profile"
        return httpx.Response(200, json={"mcp": [], "skills": [], "agents": []})

    client = _client(handler)
    payload = asyncio.run(client.get_credential_profile())
    assert payload == {"mcp": [], "skills": [], "agents": []}
    assert is_published_profile(payload) is False
    assert is_published_profile({**payload, "updated_at": "2026-12-31T12:00:00Z"}) is True

    def dark(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"code": "credential_lease_unavailable"})

    dark_client = _client(dark)
    with pytest.raises(RemoteComputeError) as excinfo:
        asyncio.run(dark_client.get_credential_profile())
    assert "credential leases are not enabled" in str(excinfo.value)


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
    published = {"mcp": [{"name": "notion", "url": "https://mcp.notion.example/mcp"}], "skills": []}
    rows = {r["name"]: r for r in definitions_status(config_dir=root, published=published)}
    assert rows["notion"] == {
        "name": "notion",
        "state": "synced",
        "reason": "local grant",
        "published": True,
    }
    assert rows["slack"]["state"] == "missing_source" and rows["slack"]["published"] is False
    assert "state=synced" in format_definitions_row(rows["notion"])


# ---------------------------------------------------------------------------
# Runner mcp.json materialisation + seed indexes
# ---------------------------------------------------------------------------


def test_materialise_mcp_json_writes_reference_values_only(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    profile = {
        "mcp": [
            {
                "name": "slack",
                "url": "https://mcp.slack.example/mcp",
                "env": [],
                "headers": ["ref:Authorization", "ref:Accept", f"Bearer {SENTINEL}"],
                "oauth": True,
            },
            {
                "name": "notion",
                "url": "https://mcp.notion.example/mcp",
                "env": [],
                "headers": [],
                "oauth": False,
            },
        ],
        "skills": [],
        "agents": [],
    }
    (cfg / "mcp.json").write_text(
        json.dumps({"mcpServers": {"existing": {"type": "http", "url": "https://e.example"}}}),
        encoding="utf-8",
    )
    names = materialise_mcp_json(cfg, profile)
    assert names == ["notion", "slack"]
    doc = json.loads((cfg / "mcp.json").read_text())
    servers = doc["mcpServers"]
    assert "existing" in servers  # merge, never clobber
    # A ref's NAME is the binding key: ref:Authorization -> Authorization: ${Authorization}.
    assert servers["slack"] == {
        "type": "http",
        "url": "https://mcp.slack.example/mcp",
        "headers": {"Authorization": "${Authorization}"},
        "auth": {"type": "oauth"},
    }
    # A transport-owned header name and a literal value are skipped, never written.
    assert "Accept" not in servers["slack"]["headers"]
    assert SENTINEL not in json.dumps(doc)
    assert servers["notion"] == {
        "type": "http",
        "url": "https://mcp.notion.example/mcp",
        "headers": {},
    }


def test_materialise_mcp_json_rejects_a_non_list_profile(tmp_path: Path) -> None:
    with pytest.raises(InvalidRequest):
        materialise_mcp_json(tmp_path, {"mcp": "nope"})


def test_ref_names_outside_the_resolver_grammar_are_refused() -> None:
    # ``secret_refs._NAME_RE`` is [A-Za-z_][A-Za-z0-9_]*: a name like
    # ``my-token`` would be stored by the server yet never substituted into
    # ${NAME} on the runner.
    profile = {
        "mcp": [
            {
                "name": "slack",
                "url": "https://mcp.slack.example/mcp",
                "env": [],
                "headers": ["ref:my-token"],
                "oauth": False,
            }
        ],
        "skills": [],
        "agents": [],
    }
    with pytest.raises(InvalidRequest):
        assert_references_only(profile)


def test_materialise_rejects_a_bad_url_and_an_unresolvable_ref(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    profile = {
        "mcp": [
            {
                "name": "insecure",
                "url": "http://insecure.example/mcp",
                "env": [],
                "headers": [],
                "oauth": False,
            },
            {
                "name": "tokenref",
                "url": "https://ok.example/mcp",
                "env": [],
                "headers": ["ref:my-token"],
                "oauth": False,
            },
            {
                "name": "good",
                "url": "https://good.example/mcp",
                "env": [],
                "headers": ["ref:MCP_GOOD_AUTHORIZATION"],
                "oauth": False,
            },
        ],
        "skills": [],
        "agents": [],
    }
    assert materialise_mcp_json(cfg, profile) == ["good", "tokenref"]
    doc = json.loads((cfg / "mcp.json").read_text())
    assert set(doc["mcpServers"]) == {"good", "tokenref"}
    assert doc["mcpServers"]["good"]["headers"] == {
        "MCP_GOOD_AUTHORIZATION": "${MCP_GOOD_AUTHORIZATION}"
    }
    # An unresolvable ref is skipped, never written out as a literal ${NAME}.
    assert doc["mcpServers"]["tokenref"]["headers"] == {}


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
    bootstrap = {
        "session_config": {
            "profile": {
                "mcp": [
                    {
                        "name": "notion",
                        "url": "https://mcp.notion.example/mcp",
                        "env": [],
                        "headers": ["ref:MCP_NOTION_AUTHORIZATION"],
                        "oauth": True,
                    }
                ],
                "skills": ["x"],
                "agents": [],
            }
        }
    }
    names = sup._apply_definitions_profile(bootstrap)
    assert names == ["notion"]
    doc = json.loads((sup.config_dir / "mcp.json").read_text())
    notion = doc["mcpServers"]["notion"]
    assert notion["headers"] == {"MCP_NOTION_AUTHORIZATION": "${MCP_NOTION_AUTHORIZATION}"}
    assert notion["auth"] == {"type": "oauth"}


def test_runner_ignores_a_malformed_profile_without_failing(tmp_path: Path) -> None:
    sup = _supervisor(tmp_path)
    assert sup._apply_definitions_profile({"session_config": {"profile": {"mcp": "nope"}}}) == []
    assert not (sup.config_dir / "mcp.json").exists()


def test_runner_rebuilds_restored_indexes_from_the_transcript(tmp_path: Path) -> None:
    sup = _supervisor(tmp_path)
    session_dir = sup.config_dir / "sessions" / SESSION_ID
    session_dir.mkdir(parents=True, exist_ok=True)
    schedule = {"id": "w1", "kind": "wake", "next_due_at": 1893456000000}
    rows = [
        {"type": "message", "text": "hello"},
        {
            "type": "custom",
            "payload": {"custom_type": "wake_schedules", "details": {"schedules": [schedule]}},
        },
    ]
    (session_dir / "transcript.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    sup.state.restore_state = "restored"
    sup._apply_seed_indexes({"session_config": {"prior_daemon_session_id": SESSION_ID}})
    entry = json.loads((sup.config_dir / "wakes" / f"{SESSION_ID}.json").read_text())
    assert entry["schedules"] == [schedule]

    # Not restored and no seed rows -> nothing is written for another id.
    other = "111111111111"
    sup.state.restore_state = "fresh"
    sup._apply_seed_indexes({"session_config": {"prior_daemon_session_id": other}})
    assert not (sup.config_dir / "wakes" / f"{other}.json").exists()


def test_runner_writes_carried_seed_rows_when_no_index_exists(tmp_path: Path) -> None:
    sup = _supervisor(tmp_path)
    sup.state.restore_state = "fresh"
    bootstrap = {
        "session_config": {
            "prior_daemon_session_id": SESSION_ID,
            "seed": {
                "source_daemon_session_id": SESSION_ID,
                "copy_trigger": "user_requested",
                "wakes": [{"id": "w1", "kind": "wake", "next_due_at": 1893456000000}],
                "monitors": [{"id": "m1", "every_ms": 60000}],
            },
        }
    }
    sup._apply_seed_indexes(bootstrap)
    wakes_entry = json.loads((sup.config_dir / "wakes" / f"{SESSION_ID}.json").read_text())
    monitors_entry = json.loads((sup.config_dir / "monitors" / f"{SESSION_ID}.json").read_text())
    assert wakes_entry["schedules"] == [{"id": "w1", "kind": "wake", "next_due_at": 1893456000000}]
    assert monitors_entry["monitors"] == [{"id": "m1", "every_ms": 60000}]


def test_runner_translates_carried_seed_cwd_off_the_laptop_path(tmp_path: Path) -> None:
    sup = _supervisor(tmp_path)
    sup.state.restore_state = "fresh"
    session_dir = sup.config_dir / "sessions" / SESSION_ID
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "desktop.json").write_text(
        json.dumps({"cwd": "/Users/someone/work/proj"}), encoding="utf-8"
    )
    bootstrap = {
        "session_config": {
            "prior_daemon_session_id": SESSION_ID,
            "seed": {
                "source_daemon_session_id": SESSION_ID,
                "copy_trigger": "user_requested",
                "wakes": [{"id": "w1", "kind": "wake", "next_due_at": 1893456000000}],
                "monitors": [{"id": "m1", "every_ms": 60000}],
            },
        }
    }
    sup._apply_seed_indexes(bootstrap)
    wakes_entry = json.loads((sup.config_dir / "wakes" / f"{SESSION_ID}.json").read_text())
    monitors_entry = json.loads((sup.config_dir / "monitors" / f"{SESSION_ID}.json").read_text())
    for entry in (wakes_entry, monitors_entry):
        assert entry["cwd"] != "/Users/someone/work/proj"
        assert entry["cwd"] == os.path.expanduser("~")


# ---------------------------------------------------------------------------
# Laptop→cloud session seed
# ---------------------------------------------------------------------------


def _laptop_root(tmp_path: Path) -> Path:
    """A laptop config root holding one session with the mesh copy set."""
    root = tmp_path / "laptop"
    session_dir = root / "sessions" / SESSION_ID
    (session_dir / "scratchpad").mkdir(parents=True)
    attachments = root / "attachments"
    attachments.mkdir(parents=True)

    (session_dir / "transcript.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "message", "text": "hello"}),
                json.dumps({"type": "message", "attachment": ATTACHMENT_REF}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (session_dir / "title.json").write_text(json.dumps({"title": "Hello cloud"}), encoding="utf-8")
    (session_dir / "origin.json").write_text(json.dumps({"device": "laptop"}), encoding="utf-8")
    (session_dir / "scratchpad" / "notes.md").write_text("notes\n", encoding="utf-8")
    # Not in the copy set: never carried.
    (session_dir / "unlisted.bin").write_bytes(b"unlisted")
    (attachments / f"{ATTACHMENT_REF}.bin").write_bytes(b"blob-bytes")
    (attachments / f"{ATTACHMENT_REF}.json").write_text("{}", encoding="utf-8")

    from local_operator.monitors import store as monitor_store
    from local_operator.wakes import store as wake_store

    wake_store.write_entry(
        root,
        SESSION_ID,
        cwd="/laptop/work",
        schedules=[
            {"id": "w1", "kind": "wake", "next_due_at": 1893456000000},
            {"kind": "wake", "next_due_at": 1893456000001},  # no id: never sent
        ],
    )
    monitor_store.write_entry(
        root, SESSION_ID, cwd="/laptop/work", monitors=[{"id": "m1", "every_ms": 60000}]
    )
    return root


def test_build_session_seed_archive_carries_the_mesh_copy_set(tmp_path: Path) -> None:
    from local_operator.remote_compute.runner import _open_tar_stream

    root = _laptop_root(tmp_path)
    built = session_seed.build_session_seed_archive(root, SESSION_ID, tmp_path / "out")
    # The archive is real zstd (backports.zstd on 3.12/3.13, where tarfile has
    # no zstd support): read it through the runner's own stream opener.
    archive, closer = _open_tar_stream(built.path)
    try:
        names = sorted(archive.getnames())
    finally:
        for item in closer:
            item.close()
    assert f"{SESSION_ID}/transcript.jsonl" in names
    assert f"{SESSION_ID}/title.json" in names
    assert f"{SESSION_ID}/origin.json" in names
    assert f"{SESSION_ID}/scratchpad/notes.md" in names
    assert f"{SESSION_ID}/attachments/{ATTACHMENT_REF}.bin" in names
    assert f"{SESSION_ID}/attachments/{ATTACHMENT_REF}.json" in names
    assert f"{SESSION_ID}/unlisted.bin" not in names
    assert all(name.startswith(f"{SESSION_ID}/") for name in names)

    copy_set = session_seed.copy_set_basenames(root, SESSION_ID)
    assert "transcript.jsonl" in copy_set and "title.json" in copy_set
    assert "scratchpad" in copy_set and "attachments" in copy_set
    assert all("/" not in name and ".." not in name for name in copy_set)

    # Rows without a string id are filtered: the seed route requires one.
    assert session_seed.read_wake_rows(root, SESSION_ID) == [
        {"id": "w1", "kind": "wake", "next_due_at": 1893456000000}
    ]
    assert session_seed.read_monitor_rows(root, SESSION_ID) == [{"id": "m1", "every_ms": 60000}]


def test_build_session_seed_archive_refuses_a_transcript_with_a_bearer(tmp_path: Path) -> None:
    from local_operator.remote_compute.runner import UnsafeSnapshotError

    root = _laptop_root(tmp_path)
    session_dir = root / "sessions" / SESSION_ID
    (session_dir / "transcript.jsonl").write_text(
        json.dumps({"type": "message", "text": "LOP_RUN_TOKEN=abc"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(UnsafeSnapshotError):
        session_seed.build_session_seed_archive(root, SESSION_ID, tmp_path / "out")


def test_seed_restore_hoists_attachments_into_the_daemon_store(tmp_path: Path) -> None:
    from local_operator.remote_compute.runner import restore_session_transcript_archive
    from local_operator.session.attachments import store_for_transcript_dir

    root = _laptop_root(tmp_path)
    built = session_seed.build_session_seed_archive(root, SESSION_ID, tmp_path / "out")
    cloud_cfg = tmp_path / "cloud"
    cloud_cfg.mkdir()
    assert restore_session_transcript_archive(built.path, cloud_cfg, SESSION_ID, run_token="tok")
    # The daemon resolves attachments at <config>/attachments, never under
    # sessions/<id> — the restored blob must be readable through its own store.
    store = store_for_transcript_dir(cloud_cfg / "sessions" / SESSION_ID)
    assert store.root == cloud_cfg / "attachments"
    assert store.has(ATTACHMENT_REF)
    blob = cloud_cfg / "attachments" / f"{ATTACHMENT_REF}.bin"
    assert blob.read_bytes() == b"blob-bytes"
    assert stat.S_IMODE(blob.stat().st_mode) == 0o600

    # A blob already in the store is never clobbered by a later restore.
    other_cfg = tmp_path / "cloud2"
    (other_cfg / "attachments").mkdir(parents=True)
    existing = other_cfg / "attachments" / f"{ATTACHMENT_REF}.bin"
    existing.write_bytes(b"existing-bytes")
    (other_cfg / "attachments" / f"{ATTACHMENT_REF}.json").write_text("{}", encoding="utf-8")
    assert restore_session_transcript_archive(built.path, other_cfg, SESSION_ID, run_token="tok")
    assert existing.read_bytes() == b"existing-bytes"


def test_seed_flow_create_upload_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
        if request.url.path == f"{CLOUD_BASE_PATH}/sessions/seed":
            return httpx.Response(
                202,
                json={
                    "session_id": "cloud-session-1",
                    "status": "provisioning",
                    "compute_mode": "cheap",
                    "pool": "on_demand",
                    "stream_url": "/v1/remote-compute/cloud/sessions/cloud-session-1/stream",
                    "seed": {
                        "state": "pending",
                        "snapshot_id": SNAPSHOT_ID,
                        "upload_url": "https://uploads.example/put/abc",
                        "upload_expires_at": "2026-12-31T12:05:00Z",
                    },
                },
            )
        if request.url.path == f"{CLOUD_BASE_PATH}/sessions/cloud-session-1/seed/complete":
            return httpx.Response(
                200,
                json={
                    "session_id": "cloud-session-1",
                    "status": "provisioning",
                    "seed": {
                        "state": "complete",
                        "snapshot_id": SNAPSHOT_ID,
                        "sha256": body["sha256"],
                        "source_daemon_session_id": SESSION_ID,
                        "wake_count": 1,
                        "monitor_count": 1,
                    },
                },
            )
        return httpx.Response(404, json={"code": "not_found"})

    async def fake_put(upload_url: str, path: Path, size_bytes: int) -> bool:
        uploaded.append((upload_url, size_bytes))
        assert path.is_file() and size_bytes > 0
        return True

    monkeypatch.setattr(session_seed, "_put_seed_archive", fake_put)
    client = _client(handler)
    result = asyncio.run(
        session_seed.seed_cloud_session(
            client,
            SESSION_ID,
            copy_trigger="user_requested",
            config_dir=root,
            model="radient/default",
            compute_mode="cheap",
        )
    )
    assert result["session_id"] == "cloud-session-1"
    assert result["prior_daemon_session_id"] == SESSION_ID
    assert result["snapshot_id"] == SNAPSHOT_ID
    assert result["seed"]["state"] == "complete"

    seed_call = seen[0]
    assert seed_call["method"] == "POST"
    assert seed_call["path"] == f"{CLOUD_BASE_PATH}/sessions/seed"
    assert seed_call["idempotency"]
    assert seed_call["body"]["client_request_id"] == seed_call["idempotency"]
    body = seed_call["body"]
    assert set(body) <= {
        "client_request_id",
        "prior_daemon_session_id",
        "session_sha256",
        "session_size_bytes",
        "copy_trigger",
        "copy_set",
        "wakes",
        "monitors",
        "title",
        "model",
        "compute_mode",
    }
    assert body["prior_daemon_session_id"] == SESSION_ID
    assert body["copy_trigger"] == "user_requested"
    assert len(body["session_sha256"]) == 64
    assert body["session_size_bytes"] > 0
    assert body["title"] == "Hello cloud"
    assert body["wakes"] == [{"id": "w1", "kind": "wake", "next_due_at": 1893456000000}]
    assert body["monitors"] == [{"id": "m1", "every_ms": 60000}]
    assert "transcript.jsonl" in body["copy_set"]
    assert all("/" not in name for name in body["copy_set"])

    assert uploaded == [("https://uploads.example/put/abc", body["session_size_bytes"])]

    complete_call = seen[1]
    assert complete_call["method"] == "POST"
    assert complete_call["path"] == f"{CLOUD_BASE_PATH}/sessions/cloud-session-1/seed/complete"
    assert complete_call["body"] == {
        "snapshot_id": SNAPSHOT_ID,
        "sha256": body["session_sha256"],
        "size_bytes": body["session_size_bytes"],
    }

    # A copy, not a move: the laptop session and its indexes are untouched.
    assert (root / "sessions" / SESSION_ID / "transcript.jsonl").is_file()
    assert session_seed.read_wake_rows(root, SESSION_ID)[0]["id"] == "w1"


def test_seed_refuses_a_response_without_session_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _laptop_root(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(202, json={"status": "provisioning"})

    async def fake_put(upload_url: str, path: Path, size_bytes: int) -> bool:
        return True

    monkeypatch.setattr(session_seed, "_put_seed_archive", fake_put)
    client = _client(handler)
    with pytest.raises(RemoteComputeError):
        asyncio.run(
            session_seed.seed_cloud_session(
                client, SESSION_ID, copy_trigger="laptop_offline", config_dir=root
            )
        )


def test_seed_client_validation_rejects_a_bad_trigger_and_prior(tmp_path: Path) -> None:
    root = _laptop_root(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request should be sent for an invalid seed body")

    client = _client(handler)
    with pytest.raises(InvalidRequest):
        asyncio.run(
            session_seed.seed_cloud_session(
                client, SESSION_ID, copy_trigger="because", config_dir=root
            )
        )
    with pytest.raises(InvalidRequest):
        asyncio.run(
            client.seed_session(
                prior_daemon_session_id="not-hex",
                session_sha256="0" * 64,
                session_size_bytes=10,
                copy_trigger="user_requested",
            )
        )


def test_seed_trims_a_long_title_and_replays_the_given_idempotency_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _laptop_root(tmp_path)
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else {}
        seen.append(
            {
                "path": request.url.path,
                "body": body,
                "key": request.headers.get("Idempotency-Key"),
            }
        )
        if request.url.path == f"{CLOUD_BASE_PATH}/sessions/seed":
            return httpx.Response(
                202,
                json={
                    "session_id": "cloud-session-2",
                    "seed": {
                        "state": "pending",
                        "snapshot_id": SNAPSHOT_ID,
                        "upload_url": "https://uploads.example/put/x",
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "session_id": "cloud-session-2",
                "seed": {"state": "complete", "snapshot_id": SNAPSHOT_ID},
            },
        )

    async def fake_put(upload_url: str, path: Path, size_bytes: int) -> bool:
        return True

    monkeypatch.setattr(session_seed, "_put_seed_archive", fake_put)
    client = _client(handler)
    result = asyncio.run(
        session_seed.seed_cloud_session(
            client,
            SESSION_ID,
            copy_trigger="user_requested",
            config_dir=root,
            title="x" * 250,
            idempotency_key="seed-retry-1",
        )
    )
    assert result["session_id"] == "cloud-session-2"
    assert seen[0]["key"] == "seed-retry-1"
    assert seen[0]["body"]["client_request_id"] == "seed-retry-1"
    assert len(seen[0]["body"]["title"]) == 200


def test_seed_routes_map_the_lease_disabled_404() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"code": "credential_lease_unavailable"})

    client = _client(handler)
    with pytest.raises(RemoteComputeError) as excinfo:
        asyncio.run(
            client.seed_session(
                prior_daemon_session_id=SESSION_ID,
                session_sha256="0" * 64,
                session_size_bytes=10,
                copy_trigger="user_requested",
            )
        )
    assert "credential leases are not enabled" in str(excinfo.value)
    with pytest.raises(RemoteComputeError) as excinfo2:
        asyncio.run(
            client.complete_session_seed(
                "cloud-session-1", snapshot_id=SNAPSHOT_ID, sha256="0" * 64
            )
        )
    assert "credential leases are not enabled" in str(excinfo2.value)
