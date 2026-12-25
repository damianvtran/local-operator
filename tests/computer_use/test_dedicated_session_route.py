"""Real ASGI/DesktopSessions tests for the shortcut Computer session ensure route."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.server import desktop as desktop_mod
from local_operator.server.desktop import require_desktop
from local_operator.server.routes import desktop_computer
from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.wakes.lock import WakeLockUnavailable, WakeWriteLock

ROUTE = "/v1/desktop/computer/session"
MODEL = {"provider": "deepseek", "model_id": "deepseek-flash", "reasoning_effort": "max"}


@pytest.fixture(autouse=True)
def isolated_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")):
            monkeypatch.delenv(name)
    return root


@pytest.fixture()
def registry():
    return importlib.import_module("local_operator.computer_use.session_registry")


@asynccontextmanager
async def running_app(root: Path, *, authorize: bool = True):
    app = FastAPI()
    app.state.config_dir = root
    app.state.config_manager = ConfigManager(root)
    if authorize:
        app.dependency_overrides[require_desktop] = lambda: None
    app.include_router(desktop_computer.router)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            yield app, client
    finally:
        pool = getattr(app.state, "desktop_sessions", None)
        if pool is not None:
            await pool.close()
        receipts = getattr(app.state, "desktop_receipts", None)
        if receipts is not None:
            receipts.close()


def session_dirs(root: Path) -> list[Path]:
    directory = root / "sessions"
    return sorted(directory.iterdir()) if directory.exists() else []


def result(response: Any) -> dict[str, Any]:
    assert response.status_code == 200, response.text
    return response.json()["result"]


@pytest.mark.asyncio()
async def test_empty_probe_returns_null_and_creates_no_session_record_or_receipt(
    isolated_root: Path, registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_app(isolated_root) as (app, client):
        response = await client.post(
            ROUTE, json={"binding": "default", "create": False, "cwd": "/does/not/exist"}
        )
        root_key = registry.root_key(isolated_root)
        assert result(response) == {
            "session_id": None,
            "binding": "default",
            "root_key": root_key,
            "revision": "",
            "created": False,
            "replayed": False,
        }
        assert len(root_key) == 64 and str(isolated_root.resolve()) not in root_key
        monkeypatch.setenv("LOCAL_OPERATOR_RELAY_URL", "https://relay.invalid/one")
        monkeypatch.setenv("LOCAL_OPERATOR_RELAY_TOKEN", "synthetic-one")
        repeated = result(await client.post(ROUTE, json={"binding": "default", "create": False}))
        assert repeated["root_key"] == root_key and repeated["revision"] == ""
        monkeypatch.setenv("LOCAL_OPERATOR_RELAY_URL", "https://relay.invalid/two")
        monkeypatch.setenv("LOCAL_OPERATOR_RELAY_TOKEN", "synthetic-two")
        assert (
            result(await client.post(ROUTE, json={"binding": "default", "create": False}))[
                "root_key"
            ]
            == root_key
        )
        assert session_dirs(isolated_root) == []
        assert not (isolated_root / "computer-use").exists()
        assert not (isolated_root / "desktop-receipts.db").exists()
        assert getattr(app.state, "desktop_sessions", None) is None


@pytest.mark.asyncio()
async def test_first_create_then_typed_voice_style_reuse_preserves_identity_and_hints(
    isolated_root: Path, registry
) -> None:
    first_cwd = isolated_root / "first"
    second_cwd = isolated_root / "second"
    first_cwd.mkdir()
    second_cwd.mkdir()
    async with running_app(isolated_root) as (_app, client):
        created = result(
            await client.post(
                ROUTE,
                json={"binding": "default", "create": True, "cwd": str(first_cwd), "model": MODEL},
            )
        )
        assert created["created"] is True and created["replayed"] is False
        session_id = created["session_id"]
        assert created["binding"] == "default"
        assert created["root_key"] == registry.root_key(isolated_root)
        persisted = registry.read_record(isolated_root, "default")
        assert persisted is not None
        assert created["revision"] == persisted.revision
        assert persisted.revision != persisted.request_id
        marker = isolated_root / "sessions" / session_id / "desktop.json"
        original_marker = json.loads(marker.read_text(encoding="utf-8"))
        assert original_marker["cwd"] == str(first_cwd.resolve())
        assert original_marker["model"]["model_id"] == "deepseek-flash"
        assert original_marker["shape"] == "computer"
        assert len(session_dirs(isolated_root)) == 1

        # New typed/voice hints, even semantically invalid ones, are not admissions
        # on a valid-record reuse.
        for create in (True, True, False):
            reused = result(
                await client.post(
                    ROUTE,
                    json={
                        "binding": "default",
                        "create": create,
                        "cwd": str(second_cwd),
                        "model": {"provider": "no-such-provider", "model_id": "ignored"},
                    },
                )
            )
            assert reused == {
                "session_id": session_id,
                "binding": "default",
                "root_key": registry.root_key(isolated_root),
                "revision": created["revision"],
                "created": False,
                "replayed": False,
            }
        assert json.loads(marker.read_text(encoding="utf-8")) == original_marker
        assert len(session_dirs(isolated_root)) == 1

        other = result(
            await client.post(
                ROUTE, json={"binding": "voice-always", "create": True, "cwd": str(second_cwd)}
            )
        )
        assert other["session_id"] != session_id
        assert other["revision"] != created["revision"]
        assert len(session_dirs(isolated_root)) == 2


@pytest.mark.asyncio()
async def test_valid_probe_after_restart_is_read_only(isolated_root: Path, registry) -> None:
    async with running_app(isolated_root) as (_app, client):
        created = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )

    async with running_app(isolated_root) as (_app, client):
        before = {
            str(path.relative_to(isolated_root)): path.read_bytes()
            for path in isolated_root.rglob("*")
            if path.is_file()
        }
        probed = result(await client.post(ROUTE, json={"binding": "default", "create": False}))
        assert probed == {
            "session_id": created["session_id"],
            "binding": "default",
            "root_key": registry.root_key(isolated_root),
            "revision": created["revision"],
            "created": False,
            "replayed": False,
        }
        after = {
            str(path.relative_to(isolated_root)): path.read_bytes()
            for path in isolated_root.rglob("*")
            if path.is_file()
        }
        assert after == before


@pytest.mark.asyncio()
async def test_legacy_shape_probe_fails_closed_without_writes_and_create_repairs_once(
    isolated_root: Path, registry
) -> None:
    async with running_app(isolated_root) as (_app, client):
        created = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )
        marker = isolated_root / "sessions" / created["session_id"] / "desktop.json"
        payload = json.loads(marker.read_text(encoding="utf-8"))
        payload.pop("shape", None)
        marker.write_text(json.dumps(payload), encoding="utf-8")

    def file_snapshot() -> dict[str, bytes]:
        return {
            str(path.relative_to(isolated_root)): path.read_bytes()
            for path in isolated_root.rglob("*")
            if path.is_file()
        }

    async with running_app(isolated_root) as (_app, client):
        before = file_snapshot()
        probe = await client.post(ROUTE, json={"binding": "default", "create": False})
        assert probe.status_code == 409, probe.text
        assert probe.json()["detail"]["code"] == "computer_session_marker_shape"
        assert file_snapshot() == before

        repaired = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )
        assert repaired == {
            "session_id": created["session_id"],
            "binding": "default",
            "root_key": registry.root_key(isolated_root),
            "revision": created["revision"],
            "created": False,
            "replayed": False,
        }
        assert json.loads(marker.read_text(encoding="utf-8"))["shape"] == "computer"
        once = file_snapshot()
        repeated = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )
        assert repeated == repaired
        assert file_snapshot() == once


@pytest.mark.asyncio()
@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        ("null", "computer_session_marker_shape"),
        ("malformed", "computer_session_marker_corrupt"),
        ("purpose", "computer_session_marker_shape"),
    ],
)
async def test_unreadable_shape_probe_fails_closed_without_writes(
    isolated_root: Path, mutation: str, code: str
) -> None:
    async with running_app(isolated_root) as (_app, client):
        created = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )
        marker = isolated_root / "sessions" / created["session_id"] / "desktop.json"
        if mutation == "malformed":
            marker.write_text("{not json", encoding="utf-8")
        else:
            payload = json.loads(marker.read_text(encoding="utf-8"))
            if mutation == "purpose":
                payload["purpose"] = "agents-config"
            else:
                payload["shape"] = None
            marker.write_text(json.dumps(payload), encoding="utf-8")

    def snapshot() -> dict[str, bytes]:
        return {
            str(path.relative_to(isolated_root)): path.read_bytes()
            for path in isolated_root.rglob("*")
            if path.is_file()
        }

    async with running_app(isolated_root) as (_app, client):
        before = snapshot()
        probe = await client.post(ROUTE, json={"binding": "default", "create": False})
        assert probe.status_code == 409, probe.text
        assert probe.json()["detail"]["code"] == code
        assert snapshot() == before


@pytest.mark.asyncio()
async def test_shape_is_published_before_the_session_id_record_is_written(
    isolated_root: Path, monkeypatch: pytest.MonkeyPatch, registry
) -> None:
    real_write = registry.write_record

    def checked_write(root, record, *, replace=None):
        if record.session_id is not None:
            marker = root / "sessions" / record.session_id / "desktop.json"
            assert json.loads(marker.read_text(encoding="utf-8"))["shape"] == "computer"
        return real_write(root, record, replace=replace)

    monkeypatch.setattr(registry, "write_record", checked_write)
    async with running_app(isolated_root) as (_app, client):
        created = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )
        assert created["created"] is True


@pytest.mark.asyncio()
async def test_computer_shape_is_present_at_first_marker_publication(
    isolated_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Observe the marker at its first write, not after the registry repair."""

    from local_operator.server.utils import desktop_sessions as pool_module

    real_write = pool_module.write_desktop_marker
    observed: list[dict[str, Any]] = []

    def observing_write(path, directory, **kwargs):
        written = real_write(path, directory, **kwargs)
        observed.append(json.loads((path / "desktop.json").read_text(encoding="utf-8")))
        return written

    monkeypatch.setattr(pool_module, "write_desktop_marker", observing_write)
    async with running_app(isolated_root) as (_app, client):
        created = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )
        assert created["created"] is True
    assert observed, "the create never reached the marker writer"
    assert all(payload.get("shape") == "computer" for payload in observed), observed


@pytest.mark.asyncio()
async def test_agent_config_origin_is_refused_before_route_or_runtime_boot(
    isolated_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A conflicting origin must not acquire Computer or configuration authority."""

    async with running_app(isolated_root) as (_app, client):
        created = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )
    session_id = created["session_id"]
    session_dir = isolated_root / "sessions" / session_id
    (session_dir / "origin.json").write_text('{"origin":"agent-config"}', encoding="utf-8")

    async with running_app(isolated_root) as (_app, client):
        for create in (False, True):
            refusal = await client.post(
                ROUTE, json={"binding": "default", "create": create, "cwd": str(isolated_root)}
            )
            assert refusal.status_code == 409, refusal.text
            assert refusal.json()["detail"]["code"] == "computer_session_origin"

    # Exercise the real owned-spawn path as well as the ASGI door. The factory
    # must reject the same conflicting durable state before applying either
    # shape; no provider or desktop capture is involved in this negative.
    from local_operator import session_factory as factory
    from local_operator.session.runtime.serving import spawn_owned_session

    shape_calls: list[str] = []
    real_config_shape = factory.apply_config_run_shape
    real_computer_shape = factory.apply_computer_copilot_shape

    def record_config(session):
        shape_calls.append("config")
        return real_config_shape(session)

    def record_computer(session):
        shape_calls.append("computer")
        return real_computer_shape(session)

    monkeypatch.setattr(factory, "apply_config_run_shape", record_config)
    monkeypatch.setattr(factory, "apply_computer_copilot_shape", record_computer)
    monkeypatch.setenv("LOP_RUNTIME_ADOPT_SESSION", "1")
    handle = None
    try:
        with pytest.raises(Exception, match="origin"):
            handle = await spawn_owned_session(
                asyncio.get_running_loop(),
                cwd=str(isolated_root),
                provider="test",
                model_id="mock",
                resume=session_id,
            )
        assert shape_calls == [], shape_calls
    finally:
        if handle is not None:
            await handle.dispose()


@pytest.mark.asyncio()
async def test_omitted_cwd_defaults_to_isolated_home(isolated_root: Path) -> None:
    async with running_app(isolated_root) as (_app, client):
        created = result(await client.post(ROUTE, json={"binding": "default", "create": True}))
        marker = isolated_root / "sessions" / created["session_id"] / "desktop.json"
        assert json.loads(marker.read_text(encoding="utf-8"))["cwd"] == str(
            (isolated_root.parent / "home").resolve()
        )


class SimulatedCrash(BaseException):
    pass


@pytest.mark.asyncio()
async def test_finished_receipt_recovers_same_id_after_restart_before_registry_persist(
    isolated_root: Path, monkeypatch: pytest.MonkeyPatch, registry
) -> None:
    real_write = registry.write_record

    def crash_before_id_persist(root, record, *, replace=None):
        if record.session_id is not None:
            raise SimulatedCrash()
        return real_write(root, record, replace=replace)

    monkeypatch.setattr(registry, "write_record", crash_before_id_persist)
    async with running_app(isolated_root) as (_app, client):
        with pytest.raises(SimulatedCrash):
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
    session_id = session_dirs(isolated_root)[0].name
    persisted = registry.read_record(isolated_root, "default")
    assert persisted is not None and persisted.session_id is None
    monkeypatch.setattr(registry, "write_record", real_write)
    marker = isolated_root / "sessions" / session_id / "desktop.json"
    legacy_marker = json.loads(marker.read_text(encoding="utf-8"))
    legacy_marker.pop("shape", None)
    marker.write_text(json.dumps(legacy_marker), encoding="utf-8")

    async with running_app(isolated_root) as (_app, client):
        replayed = result(
            await client.post(
                ROUTE,
                json={
                    "binding": "default",
                    "create": True,
                    "cwd": str(isolated_root / "new-hints-are-ignored"),
                },
            )
        )
        assert replayed == {
            "session_id": session_id,
            "binding": "default",
            "root_key": registry.root_key(isolated_root),
            "revision": persisted.revision,
            "created": False,
            "replayed": True,
        }
        recovered = registry.read_record(isolated_root, "default")
        assert recovered is not None
        assert (recovered.request_id, recovered.revision) == (
            persisted.request_id,
            persisted.revision,
        )
        assert [path.name for path in session_dirs(isolated_root)] == [session_id]
        assert json.loads(marker.read_text(encoding="utf-8"))["shape"] == "computer"


@pytest.mark.asyncio()
async def test_pending_crash_receipt_fails_closed_without_duplicating_conversation(
    isolated_root: Path, monkeypatch: pytest.MonkeyPatch, registry
) -> None:
    real_create = DesktopSessions.create

    async def create_then_crash(self, *args, **kwargs):
        await real_create(self, *args, **kwargs)
        raise SimulatedCrash()

    monkeypatch.setattr(DesktopSessions, "create", create_then_crash)
    async with running_app(isolated_root) as (_app, client):
        with pytest.raises(SimulatedCrash):
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
    before = [path.name for path in session_dirs(isolated_root)]
    assert len(before) == 1
    persisted = registry.read_record(isolated_root, "default")
    assert persisted is not None and persisted.session_id is None
    monkeypatch.setattr(DesktopSessions, "create", real_create)

    async with running_app(isolated_root) as (_app, client):
        for create in (False, True, True):
            refusal = await client.post(
                ROUTE, json={"binding": "default", "create": create, "cwd": str(isolated_root)}
            )
            assert refusal.status_code == 409, refusal.text
            assert refusal.json()["detail"]["code"] == "computer_session_indeterminate"
            assert [path.name for path in session_dirs(isolated_root)] == before
            current = registry.read_record(isolated_root, "default")
            assert current is not None
            assert (current.request_id, current.revision) == (
                persisted.request_id,
                persisted.revision,
            )


@pytest.mark.asyncio()
async def test_failure_before_claim_clears_only_empty_record_and_corrected_hints_retry(
    isolated_root: Path, registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    cleared = []
    real_clear = registry.clear_record

    def capture_clear(root, expected):
        cleared.append(expected)
        return real_clear(root, expected)

    monkeypatch.setattr(registry, "clear_record", capture_clear)
    async with running_app(isolated_root) as (_app, client):
        refused = await client.post(
            ROUTE,
            json={
                "binding": "default",
                "create": True,
                "cwd": str(isolated_root / "missing"),
            },
        )
        assert refused.status_code == 409, refused.text
        assert registry.read_record(isolated_root, "default") is None
        assert session_dirs(isolated_root) == []

        corrected = result(
            await client.post(
                ROUTE,
                json={
                    "binding": "default",
                    "create": True,
                    "cwd": str(isolated_root),
                    "model": MODEL,
                },
            )
        )
        assert corrected["created"] is True and corrected["replayed"] is False
        assert len(cleared) == 1
        assert corrected["revision"] != cleared[0].revision
        assert len(session_dirs(isolated_root)) == 1


@pytest.mark.asyncio()
async def test_confirmed_deletion_allows_one_converged_replacement(
    isolated_root: Path, registry
) -> None:
    async with running_app(isolated_root) as (_app, client):
        first = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )
    previous = registry.read_record(isolated_root, "default")
    assert previous is not None and previous.revision == first["revision"]
    shutil.rmtree(isolated_root / "sessions" / first["session_id"])

    def file_snapshot() -> dict[str, bytes]:
        return {
            str(path.relative_to(isolated_root)): path.read_bytes()
            for path in isolated_root.rglob("*")
            if path.is_file()
        }

    async with running_app(isolated_root) as (_app, client):
        # Restarted app + deleted record: the probe must not clear the record,
        # create a receipt/pool database, or change any other durable byte.
        before_probe = file_snapshot()
        probe = result(await client.post(ROUTE, json={"binding": "default", "create": False}))
        assert probe == {
            "session_id": None,
            "binding": "default",
            "root_key": registry.root_key(isolated_root),
            "revision": previous.revision,
            "created": False,
            "replayed": False,
        }
        assert file_snapshot() == before_probe

        replacement = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )
        assert replacement["session_id"] != first["session_id"]
        assert replacement["created"] is True and replacement["replayed"] is False
        assert replacement["revision"] != previous.revision
        current = registry.read_record(isolated_root, "default")
        assert current is not None
        assert current.request_id != previous.request_id
        assert current.revision == replacement["revision"]
        assert len(session_dirs(isolated_root)) == 1

        reused = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )
        assert reused["session_id"] == replacement["session_id"]
        assert reused["revision"] == replacement["revision"]
        assert reused["created"] is False and reused["replayed"] is False
        assert len(session_dirs(isolated_root)) == 1


@pytest.mark.parametrize(
    "kind",
    [
        "record-corrupt",
        "record-future",
        "record-symlink",
        "marker-corrupt",
        "marker-future",
        "marker-model-null",
        "marker-shape-foreign",
        "marker-purpose",
        "marker-symlink",
        "session-symlink",
        "unknown-owner",
    ],
)
@pytest.mark.asyncio()
async def test_unknown_or_corrupt_state_fails_closed_without_replacement(
    isolated_root: Path, monkeypatch: pytest.MonkeyPatch, registry, kind: str
) -> None:
    async with running_app(isolated_root) as (_app, client):
        created = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )
        session_id = created["session_id"]
        record_path = registry.record_path(isolated_root, "default")
        session_dir = isolated_root / "sessions" / session_id
        marker = session_dir / "desktop.json"

        if kind == "record-corrupt":
            record_path.write_text("{broken", encoding="utf-8")
        elif kind == "record-future":
            payload = json.loads(record_path.read_text(encoding="utf-8"))
            payload["schema_version"] = 99
            record_path.write_text(json.dumps(payload), encoding="utf-8")
        elif kind == "record-symlink":
            backup = isolated_root / "record-backup.json"
            record_path.rename(backup)
            record_path.symlink_to(backup)
        elif kind == "marker-corrupt":
            marker.write_text("{broken", encoding="utf-8")
        elif kind == "marker-future":
            payload = json.loads(marker.read_text(encoding="utf-8"))
            payload["version"] = 99
            marker.write_text(json.dumps(payload), encoding="utf-8")
        elif kind == "marker-model-null":
            payload = json.loads(marker.read_text(encoding="utf-8"))
            payload["model"] = None
            marker.write_text(json.dumps(payload), encoding="utf-8")
        elif kind == "marker-shape-foreign":
            payload = json.loads(marker.read_text(encoding="utf-8"))
            payload["shape"] = "foreign"
            marker.write_text(json.dumps(payload), encoding="utf-8")
        elif kind == "marker-purpose":
            payload = json.loads(marker.read_text(encoding="utf-8"))
            payload["purpose"] = "agents-config"
            marker.write_text(json.dumps(payload), encoding="utf-8")
        elif kind == "marker-symlink":
            backup = session_dir / "marker-backup"
            marker.rename(backup)
            marker.symlink_to(backup)
        elif kind == "session-symlink":
            backup = isolated_root / "sessions" / "held-session"
            session_dir.rename(backup)
            session_dir.symlink_to(backup, target_is_directory=True)
        else:
            monkeypatch.setattr(registry, "_current_uid", lambda: 987654321)

        before = [path.name for path in session_dirs(isolated_root)]
        refusal = await client.post(
            ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
        )
        assert refusal.status_code == 409, refusal.text
        assert refusal.json()["detail"]["code"].startswith("computer_session_")
        assert [path.name for path in session_dirs(isolated_root)] == before


@pytest.mark.asyncio()
async def test_invalid_binding_cwd_and_model_leave_no_binding_or_hidden_session(
    isolated_root: Path, registry
) -> None:
    async with running_app(isolated_root) as (_app, client):
        for index, binding in enumerate(("../default", "default/other", "..", "a" * 65, "Default")):
            response = await client.post(
                ROUTE, json={"binding": binding, "create": True, "cwd": str(isolated_root)}
            )
            assert response.status_code == 422, (binding, response.text)
            assert registry.read_record(isolated_root, f"invalid-{index}") is None
        assert not (isolated_root / "computer-use").exists()

        bad_model = await client.post(
            ROUTE,
            json={
                "binding": "bad-model",
                "create": True,
                "cwd": str(isolated_root),
                "model": {"provider": "no-such-provider", "model_id": "no-such-model"},
            },
        )
        assert bad_model.status_code == 422, bad_model.text
        assert registry.read_record(isolated_root, "bad-model") is None
        assert session_dirs(isolated_root) == []


@pytest.mark.asyncio()
async def test_route_keeps_real_require_desktop_auth(
    isolated_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(desktop_mod, "_SPAWN_BEARER", None)
    monkeypatch.setattr(desktop_mod, "_CLAIMED", None)
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_TOKEN", raising=False)
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)
    async with running_app(isolated_root, authorize=False) as (_app, client):
        body = {"binding": "default", "create": False, "cwd": str(isolated_root)}
        assert (await client.post(ROUTE, json=body)).status_code == 503

        token = "synthetic-desktop-token"
        origin = "http://localhost:5187"
        monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
        monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", origin)
        assert (await client.post(ROUTE, json=body, headers={"Origin": origin})).status_code == 401
        assert (
            await client.post(
                ROUTE,
                json=body,
                headers={"Origin": origin, "Authorization": "Bearer wrong"},
            )
        ).status_code == 401
        allowed = await client.post(
            ROUTE,
            json=body,
            headers={"Origin": origin, "Authorization": f"Bearer {token}"},
        )
        assert result(allowed)["session_id"] is None
        assert session_dirs(isolated_root) == []


@pytest.mark.asyncio()
async def test_twelve_concurrent_independent_apps_converge_on_one_session(
    isolated_root: Path, registry
) -> None:
    async with (
        running_app(isolated_root) as (_app1, client1),
        running_app(isolated_root) as (_app2, client2),
    ):
        clients = (client1, client2)
        responses = await asyncio.gather(
            *[
                clients[index % 2].post(
                    ROUTE,
                    json={
                        "binding": "default",
                        "create": True,
                        "cwd": str(isolated_root),
                        "model": MODEL if index == 0 else None,
                    },
                )
                for index in range(12)
            ]
        )
        payloads = [result(response) for response in responses]
        assert len({payload["session_id"] for payload in payloads}) == 1
        assert sum(payload["created"] for payload in payloads) == 1
        assert sum(payload["replayed"] for payload in payloads) == 0
        assert len({payload["revision"] for payload in payloads}) == 1
        assert {payload["root_key"] for payload in payloads} == {registry.root_key(isolated_root)}
        assert len(session_dirs(isolated_root)) == 1


@pytest.mark.asyncio()
async def test_lock_contention_maps_to_one_retryable_typed_refusal(
    isolated_root: Path, registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = registry.make_lock(isolated_root, "default")
    held.acquire()
    try:
        # Test-only zero wait: the product retains the measured/shared 15 s bound.
        monkeypatch.setattr(registry, "LOCK_WAIT_S", 0)
        async with running_app(isolated_root) as (_app, client):
            refusal = await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        assert refusal.status_code == 503, refusal.text
        assert refusal.json()["detail"]["code"] == "computer_session_lock_busy"
        assert refusal.json()["detail"]["retryable"] is True
        assert refusal.json()["detail"]["retry_after_ms"] > 0
        assert refusal.headers["Retry-After"]
        assert session_dirs(isolated_root) == []
    finally:
        held.release()


@pytest.mark.asyncio()
async def test_lock_unavailable_maps_to_retryable_typed_refusal(
    isolated_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(self):
        raise WakeLockUnavailable("synthetic lock open refusal")

    monkeypatch.setattr(WakeWriteLock, "acquire", unavailable)
    async with running_app(isolated_root) as (_app, client):
        refusal = await client.post(
            ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
        )
    assert refusal.status_code == 503, refusal.text
    assert refusal.json()["detail"]["code"] == "computer_session_lock_unavailable"
    assert refusal.json()["detail"]["retryable"] is True
    assert session_dirs(isolated_root) == []


@pytest.mark.asyncio()
async def test_ten_real_create_lock_holds_are_measured_and_bindings_stay_independent(
    isolated_root: Path, monkeypatch: pytest.MonkeyPatch, registry
) -> None:
    holds: list[float] = []
    active: dict[int, float] = {}
    real_acquire = WakeWriteLock.acquire
    real_release = WakeWriteLock.release

    def acquire(self):
        real_acquire(self)
        active[id(self)] = time.perf_counter()

    def release(self):
        started = active.pop(id(self), None)
        real_release(self)
        if started is not None:
            holds.append(time.perf_counter() - started)

    monkeypatch.setattr(WakeWriteLock, "acquire", acquire)
    monkeypatch.setattr(WakeWriteLock, "release", release)
    async with running_app(isolated_root) as (_app, client):
        payloads = [
            result(
                await client.post(
                    ROUTE,
                    json={"binding": f"binding-{index}", "create": True, "cwd": str(isolated_root)},
                )
            )
            for index in range(10)
        ]

    assert len({payload["session_id"] for payload in payloads}) == 10
    assert len({payload["revision"] for payload in payloads}) == 10
    assert {payload["root_key"] for payload in payloads} == {registry.root_key(isolated_root)}
    assert all(payload["created"] for payload in payloads)
    assert len(holds) == 10, holds
    median_ms = statistics.median(holds) * 1000
    max_ms = max(holds) * 1000
    print(f"LOCK_HOLD_MEASUREMENT n={len(holds)} median_ms={median_ms:.3f} max_ms={max_ms:.3f}")
    assert median_ms >= 0 and max_ms >= median_ms


async def _cross_process_entry(root: str) -> None:
    async with running_app(Path(root)) as (_app, client):
        response = await client.post(
            ROUTE, json={"binding": "default", "create": True, "cwd": root}
        )
        print(
            json.dumps({"status": response.status_code, "result": response.json().get("result")}),
            flush=True,
        )


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group teardown is exercised here")
def test_cross_process_ensure_converges_through_real_store_and_lock(
    isolated_root: Path, registry
) -> None:
    repo = Path(__file__).resolve().parents[2]
    program = (
        "import asyncio,sys; "
        "from tests.computer_use.test_dedicated_session_route import _cross_process_entry; "
        "asyncio.run(_cross_process_entry(sys.argv[1]))"
    )
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(isolated_root.parent / "home"),
        "LOCAL_OPERATOR_CONFIG_DIR": str(isolated_root),
        "PYTHONPATH": str(repo),
        "TERM": "xterm-256color",
    }
    if os.name == "nt":  # pragma: no cover - skipped above
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", program, str(isolated_root)],
            cwd=repo,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        for _ in range(4)
    ]
    outcomes: list[tuple[str, str]] = []
    try:
        for process in processes:
            outcomes.append(process.communicate(timeout=120))
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.communicate(timeout=10)

    payloads = []
    for process, (stdout, stderr) in zip(processes, outcomes, strict=True):
        assert process.returncode == 0, stderr
        payloads.append(json.loads(stdout.strip().splitlines()[-1]))
    assert all(payload["status"] == 200 for payload in payloads)
    results = [payload["result"] for payload in payloads]
    assert len({payload["session_id"] for payload in results}) == 1
    assert len({payload["revision"] for payload in results}) == 1
    assert {payload["root_key"] for payload in results} == {registry.root_key(isolated_root)}
    assert sum(payload["created"] for payload in results) == 1
    assert len(session_dirs(isolated_root)) == 1


@pytest.mark.asyncio()
async def test_ensure_marker_runtime_boot_supports_direct_worker_and_multistep_turns(
    isolated_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real ensure -> marker -> owned runtime, with only provider I/O scripted."""

    from local_operator.analytics.recorder import reset_recorder_for_test
    from local_operator.analytics.store import AnalyticsStore
    from local_operator.harness.types import (
        ChatRequest,
        Message,
        StreamEndEvent,
        StreamTextDelta,
        StreamToolCallDelta,
    )
    from local_operator.session.runtime.serving import spawn_owned_session
    from local_operator.session_factory import COMPUTER_COPILOT_PREAMBLE
    from tests.computer_use.conftest import MockComputerHostServer
    from tests.e2e.harness import last_user_text

    async with running_app(isolated_root) as (_app, client):
        created = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )
    session_id = created["session_id"]
    marker = isolated_root / "sessions" / session_id / "desktop.json"
    assert json.loads(marker.read_text(encoding="utf-8"))["shape"] == "computer"

    reset_recorder_for_test(AnalyticsStore(isolated_root / "analytics.db"))
    host = MockComputerHostServer(isolated_root)
    handle: Any = None
    parent_requests: list[ChatRequest] = []
    child_requests: list[ChatRequest] = []
    worker_answered = asyncio.Event()
    parent_calls = 0

    async def scripted(request: ChatRequest, signal: Any):
        nonlocal parent_calls
        del signal
        names = {tool.name for tool in request.tools}
        system = "\n".join(request.system_blocks)
        if COMPUTER_COPILOT_PREAMBLE not in system:
            # The worker child is a normal background subagent: full child
            # toolset (not the old restricted {computer, send}) and no copilot
            # preamble of its own.
            child_requests.append(request)
            assert {"bash", "read", "send"} <= names, names
            assert "<computer-copilot>" not in system
            yield StreamTextDelta(delta="Synthetic worker complete.")
            yield StreamEndEvent(stop_reason="stop")
            worker_answered.set()
            return

        parent_requests.append(request)
        parent_calls += 1
        call = parent_calls
        assert COMPUTER_COPILOT_PREAMBLE in system
        assert "<computer-copilot>" in system
        if call == 1:
            assert last_user_text(request) == "Answer directly: what is two plus two?"
            yield StreamTextDelta(delta="Four.")
            yield StreamEndEvent(stop_reason="stop")
        elif call == 2:
            assert last_user_text(request) == "Create the bounded synthetic note."
            yield StreamToolCallDelta(index=0, id="bounded-start", name="computer")
            yield StreamToolCallDelta(
                index=0,
                argument_delta=json.dumps(
                    {
                        "op": "worker_start",
                        "goal": "Create the synthetic note.",
                        "app_id": "com.example.Notes",
                        "lease_mode": "input",
                        "max_steps": 2,
                    }
                ),
            )
            yield StreamEndEvent(stop_reason="toolUse")
        elif call == 3:
            yield StreamTextDelta(delta="Bounded worker started.")
            yield StreamEndEvent(stop_reason="stop")
        elif call == 4:
            assert last_user_text(request) == "Inspect the synthetic Notes AX tree."
            yield StreamToolCallDelta(index=0, id="ax-first", name="computer")
            yield StreamToolCallDelta(
                index=0,
                argument_delta=json.dumps(
                    {"op": "observe", "mode": "ax", "app_id": "com.example.Notes"}
                ),
            )
            yield StreamEndEvent(stop_reason="toolUse")
        elif call == 5:
            yield StreamTextDelta(delta="Synthetic AX summary.")
            yield StreamEndEvent(stop_reason="stop")
        else:
            raise AssertionError(f"unexpected parent model call {call}: {last_user_text(request)}")

    try:
        monkeypatch.setenv("LOP_RUNTIME_ADOPT_SESSION", "1")
        handle = await asyncio.wait_for(
            spawn_owned_session(
                asyncio.get_running_loop(),
                cwd=str(isolated_root),
                provider="test",
                model_id="mock",
                resume=session_id,
            ),
            timeout=60,
        )
        session = handle._session
        session.set_conversation_name("Synthetic Computer")
        monkeypatch.setattr(session, "_stream_fn", scripted)
        monkeypatch.setattr(session, "_ensure_wake_supervisor", lambda: None)
        handle._auto_approve = True
        original_route = (session.model.provider, session.model.model_id)
        assert "computer" in {tool.name for tool in session._tools}

        await asyncio.wait_for(
            handle.prompt("Answer directly: what is two plus two?", wait_complete=True),
            timeout=20,
        )
        assert parent_calls == 1 and not child_requests

        await asyncio.wait_for(
            handle.prompt("Create the bounded synthetic note.", wait_complete=True), timeout=20
        )
        assert parent_calls == 3
        await asyncio.wait_for(worker_answered.wait(), timeout=10)
        controller = session._computer_worker
        assert controller is not None and len(controller._workers) == 1
        record = next(iter(controller._workers.values()))
        assert record.goal == "Create the synthetic note."
        if record._watcher_task is not None:
            await asyncio.wait_for(record._watcher_task, timeout=10)
        assert record.state == "completed", record.last_error
        assert len(child_requests) == 1

        await asyncio.wait_for(
            handle.prompt("Inspect the synthetic Notes AX tree.", wait_complete=True), timeout=20
        )
        assert parent_calls == 5
        assert any(request["path"] == "/observe" for request in host.requests)
        assert (session.model.provider, session.model.model_id) == original_route
        assert all(
            (request.model.provider, request.model.model_id) == original_route
            for request in parent_requests
        )

        public_text = [
            message.text
            for message in session.history()
            if isinstance(message, Message)
            and message.role == "assistant"
            and not message.tool_calls
            and message.text
        ]
        assert public_text[-3:] == ["Four.", "Bounded worker started.", "Synthetic AX summary."]
        assert all(
            "worker_start" not in text and "argument_delta" not in text for text in public_text
        )
    finally:
        if handle is not None:
            await handle.dispose()
        host.close()
        reset_recorder_for_test()


@pytest.mark.asyncio()
@pytest.mark.parametrize("claim_kind", ["pending", "finished"])
@pytest.mark.parametrize("tamper", ["deleted", "empty_file", "fresh_empty_db"])
async def test_deleted_or_replaced_receipt_db_fails_closed_for_pending_and_finished_claims(
    isolated_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry,
    claim_kind: str,
    tamper: str,
) -> None:
    """BLOCKER-2: Deleting or replacing desktop-receipts.db never mints a duplicate."""
    import sqlite3

    real_create = DesktopSessions.create
    real_write = registry.write_record
    if claim_kind == "pending":

        async def create_then_crash(self, *args, **kwargs):
            await real_create(self, *args, **kwargs)
            raise SimulatedCrash()

        monkeypatch.setattr(DesktopSessions, "create", create_then_crash)
    else:

        def crash_before_id_persist(root, record, *, replace=None):
            if record.session_id is not None:
                raise SimulatedCrash()
            return real_write(root, record, replace=replace)

        monkeypatch.setattr(registry, "write_record", crash_before_id_persist)

    async with running_app(isolated_root) as (_app, client):
        with pytest.raises(SimulatedCrash):
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )

    if claim_kind == "pending":
        monkeypatch.setattr(DesktopSessions, "create", real_create)
    else:
        monkeypatch.setattr(registry, "write_record", real_write)

    before_dirs = [path.name for path in session_dirs(isolated_root)]
    assert len(before_dirs) == 1
    db_path = isolated_root / "desktop-receipts.db"
    for suffix in ("", "-wal", "-shm"):
        Path(f"{db_path}{suffix}").unlink(missing_ok=True)
    if tamper == "empty_file":
        db_path.write_bytes(b"")
    elif tamper == "fresh_empty_db":
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "CREATE TABLE receipts ("
                "id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, result TEXT)"
            )
            conn.commit()
        finally:
            conn.close()

    async with running_app(isolated_root) as (_app, client):
        for create in (False, True):
            refusal = await client.post(
                ROUTE, json={"binding": "default", "create": create, "cwd": str(isolated_root)}
            )
            assert refusal.status_code == 409, refusal.text
            assert refusal.json()["detail"]["code"] == "computer_session_indeterminate"
            assert refusal.json()["detail"]["retryable"] is False
            assert [path.name for path in session_dirs(isolated_root)] == before_dirs


@pytest.mark.asyncio()
@pytest.mark.parametrize("target_kind", ["db", "wal"])
async def test_symlinked_receipt_db_or_wal_fails_closed_409_leaving_outside_target_untouched(
    isolated_root: Path,
    tmp_path: Path,
    target_kind: str,
) -> None:
    """BLOCKER-3: Symlinked desktop-receipts.db or -wal fails closed 409 without touching target."""
    from local_operator.server.routes import desktop_sessions as desktop_sessions_route

    outside = tmp_path / "outside-target.bin"
    sentinel = b"sentinel-outside-bytes-untouched"
    outside.write_bytes(sentinel)
    db_path = isolated_root / "desktop-receipts.db"
    if target_kind == "db":
        db_path.symlink_to(outside)
    else:
        Path(f"{db_path}-wal").symlink_to(outside)

    async with running_app(isolated_root) as (app, client):
        app.include_router(desktop_sessions_route.router)
        refusal = await client.post(
            ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
        )
        assert refusal.status_code == 409, refusal.text
        assert refusal.json()["detail"] == {
            "code": "computer_session_receipt_unsafe",
            "retryable": False,
        }
        assert session_dirs(isolated_root) == []
        assert outside.read_bytes() == sentinel

        ordinary = await client.post(
            "/v1/desktop/sessions",
            json={"request_id": "11111111-1111-4111-8111-111111111111", "cwd": str(isolated_root)},
        )
        assert ordinary.status_code == 409, ordinary.text
        assert ordinary.json()["detail"] == {
            "code": "computer_session_receipt_unsafe",
            "retryable": False,
        }
        assert session_dirs(isolated_root) == []
        assert outside.read_bytes() == sentinel


@pytest.mark.asyncio()
async def test_pinned_computer_receipt_survives_wal_checkpoint_stt_interop_and_restart(
    isolated_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry,
) -> None:
    """WAL checkpoints, STT writes, and restarts must never trigger false-positive 409s."""
    import sqlite3

    from local_operator.session.channel_spend import ChannelSpendRecord

    real_write = registry.write_record

    def crash_before_id_persist(root, record, *, replace=None):
        if record.session_id is not None:
            raise SimulatedCrash()
        return real_write(root, record, replace=replace)

    monkeypatch.setattr(registry, "write_record", crash_before_id_persist)
    async with running_app(isolated_root) as (app, client):
        with pytest.raises(SimulatedCrash):
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        session_id = session_dirs(isolated_root)[0].name
        store = app.state.desktop_receipts

        # Interleave STT receipt writes on the SAME DesktopReceipts store.
        spend = ChannelSpendRecord(
            record_id="stt-interop-1",
            channel="stt",
            provider="openai",
            model="whisper-1",
            units=3.0,
            unit="seconds",
            amount_micro=1000,
        )
        stored_record, claim_key = store.issue_stt(spend)
        assert claim_key is not None and stored_record.record_id == "stt-interop-1"
        store.claim_stt(session_id, [claim_key])

        # Force WAL checkpoint and close so -wal/-shm are truncated/unlinked cleanly.
        conn = sqlite3.connect(isolated_root / "desktop-receipts.db")
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        finally:
            conn.close()

    monkeypatch.setattr(registry, "write_record", real_write)
    # Clean restart: SQLite recreates -shm/-wal fresh while main DB inode matches pin.
    async with running_app(isolated_root) as (_app, client):
        replayed = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )
        assert replayed["session_id"] == session_id
        assert replayed["replayed"] is True
        assert replayed["created"] is False
        assert [path.name for path in session_dirs(isolated_root)] == [session_id]


@pytest.mark.asyncio()
async def test_computer_origin_allows_benign_metadata_and_rejects_foreign_owner(
    isolated_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty origin with benign metadata stays valid; foreign st_uid fails closed."""
    from local_operator.session import retention

    async with running_app(isolated_root) as (_app, client):
        created = result(
            await client.post(
                ROUTE, json={"binding": "default", "create": True, "cwd": str(isolated_root)}
            )
        )
        session_id = created["session_id"]
        origin_path = isolated_root / "sessions" / session_id / "origin.json"
        origin_path.write_text(
            json.dumps({"origin": "", "version": 1, "note": "benign"}),
            encoding="utf-8",
        )
        probed = result(await client.post(ROUTE, json={"binding": "default", "create": False}))
        assert probed["session_id"] == session_id

        monkeypatch.setattr(retention, "_current_uid", lambda: 987654321)
        refusal = await client.post(ROUTE, json={"binding": "default", "create": False})
        assert refusal.status_code == 409, refusal.text
        assert refusal.json()["detail"]["code"] == "computer_session_origin"


@pytest.mark.asyncio()
async def test_probe_fast_path_rejects_mismatched_pool_root_409(
    isolated_root: Path,
    tmp_path: Path,
) -> None:
    """R2-M2: create=False fast probe checks canonical pool root and returns 409 on mismatch."""
    other_root = tmp_path / "other-config-root"
    other_root.mkdir()
    foreign_pool = DesktopSessions(other_root)
    try:
        async with running_app(isolated_root) as (app, client):
            app.state.desktop_sessions = foreign_pool
            refusal = await client.post(ROUTE, json={"binding": "default", "create": False})
            assert refusal.status_code == 409, refusal.text
            assert refusal.json()["detail"] == {
                "code": "computer_session_owner_unknown",
                "retryable": False,
            }
    finally:
        await foreign_pool.close()
