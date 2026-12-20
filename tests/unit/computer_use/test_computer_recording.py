"""Unit tests for computer tool screen recording (record_start / record_stop / record_status)."""

from __future__ import annotations

import os
import stat
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from local_operator.computer_use import state as state_store
from local_operator.computer_use.backend import (
    _MUTATING_ENDPOINTS,
    ComputerHostClient,
    ComputerHostError,
)
from local_operator.computer_use.policy import ComputerPolicyStore
from local_operator.computer_use.protocol import (
    ErrorCode,
    RecordStartResult,
    RecordStatusResult,
    RecordStopResult,
    Rect,
)
from local_operator.computer_use.recording import (
    COMPUTER_RECORDINGS_DIRNAME,
    RECORD_DEFAULT_FPS,
    RECORD_DEFAULT_MAX_BYTES,
    RECORD_DEFAULT_MAX_WIDTH,
    RECORD_DEFAULT_TIMEOUT_S,
    RECORD_MAX_BYTES,
    RECORD_MAX_FPS,
    RECORD_MAX_TIMEOUT_S,
    RECORD_MAX_WIDTH,
    RECORD_MIN_BYTES,
    RECORD_MIN_FPS,
    RECORD_MIN_TIMEOUT_S,
    RECORD_MIN_WIDTH,
    SCREEN_RECORDING_VIDEO_CAPABILITY,
    format_record_start_result,
    format_record_status_result,
    format_record_stop_result,
    resolve_recording_path,
    validate_record_start_args,
)
from local_operator.computer_use.tool import (
    READ_ONLY_OPS,
    _computer_tier_for,
    build_computer_tool,
)
from local_operator.computer_use.trajectory import TrajectoryStore
from local_operator.computer_use.worker import (
    WORKER_ALLOWED_COMPUTER_OPS,
    ComputerUseWorkerController,
    ComputerUseWorkerRecord,
)
from local_operator.harness.types import ToolContext
from tests.computer_use.conftest import MockComputerHostServer


class RecordingMockHost(MockComputerHostServer):
    """Mock loopback ``proto: 1`` companion supporting ``screen_recording_video``."""

    def __init__(
        self,
        config_root: Path,
        *,
        advertise_recording: bool = True,
    ) -> None:
        self.advertise_recording = advertise_recording
        self.active_recording: dict[str, Any] | None = None
        self.unconsumed_stopped: dict[str, Any] | None = None
        self.last_stopped: dict[str, Any] | None = None
        self.next_record_start_error: tuple[int, str, str, dict[str, Any]] | None = None
        self.dropped_secure_frames_on_stop: int = 0
        self.event_count_on_stop: int = 7
        self._rec_counter = 0
        super().__init__(config_root)

    def _capabilities(self) -> list[str]:
        caps = sorted(state_store.KNOWN_CAPABILITIES)
        if self.advertise_recording:
            caps.append(SCREEN_RECORDING_VIDEO_CAPABILITY)
        return caps

    def _dispatch(self, path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        req_id = str(env.get("request_id", "req"))
        params = env.get("params") or {}

        if path == "/status":
            code, payload = super()._dispatch(path, env)
            if code == 200 and payload.get("ok"):
                payload["result"]["capabilities"] = self._capabilities()
            return code, payload

        if path == "/record/start":
            if self.next_record_start_error is not None:
                status, err_code, err_msg, err_details = self.next_record_start_error
                self.next_record_start_error = None
                return self._err(status, req_id, err_code, err_msg, details=err_details)
            if self.active_recording is not None:
                return self._err(
                    409,
                    req_id,
                    ErrorCode.RECORDING_ACTIVE.value,
                    "A screen recording is already active.",
                    details={"recording_id": self.active_recording["recording_id"]},
                )
            self._rec_counter += 1
            rec_id = f"rec-{self._rec_counter}"
            out_path = str(params["path"])
            events_path = (
                str(Path(out_path).with_suffix(".events.jsonl"))
                if params.get("record_events", True)
                else None
            )
            max_width = int(params.get("max_width", RECORD_DEFAULT_MAX_WIDTH))
            width = min(max_width, 1600)
            height = 1000
            started = {
                "recording_id": rec_id,
                "path": out_path,
                "events_path": events_path,
                "scope": params["scope"],
                "app_id": params.get("app_id"),
                "window_id": params.get("window_id"),
                "width": width,
                "height": height,
                "fps": int(params.get("fps", RECORD_DEFAULT_FPS)),
                "show_cursor": bool(params.get("show_cursor", True)),
                "timeout_s": int(params.get("timeout_s", RECORD_DEFAULT_TIMEOUT_S)),
                "max_bytes": int(params.get("max_bytes", RECORD_DEFAULT_MAX_BYTES)),
                "started_at": time.time(),
                "capture_bounds": {"x": 0.0, "y": 0.0, "width": 1600.0, "height": 1000.0},
                "backing_scale": 2.0,
            }
            self.active_recording = started
            return self._ok(req_id, started)

        if path == "/record/status":
            last_receipt = self.unconsumed_stopped or self.last_stopped
            if self.active_recording is not None:
                rec = self.active_recording
                return self._ok(
                    req_id,
                    {
                        "active": True,
                        "recording_id": rec["recording_id"],
                        "path": rec["path"],
                        "events_path": rec["events_path"],
                        "elapsed_s": 2.5,
                        "frame_count": 75,
                        "bytes": 1_572_864,
                        "width": rec["width"],
                        "height": rec["height"],
                        "fps": rec["fps"],
                        "last_stopped": last_receipt,
                    },
                )
            return self._ok(
                req_id,
                {
                    "active": False,
                    "recording_id": None,
                    "path": None,
                    "events_path": None,
                    "elapsed_s": 0.0,
                    "frame_count": 0,
                    "bytes": 0,
                    "width": None,
                    "height": None,
                    "fps": None,
                    "last_stopped": last_receipt,
                },
            )

        if path == "/record/stop":
            requested_id = params.get("recording_id")
            if self.active_recording is not None:
                rec = self.active_recording
                if requested_id is not None and requested_id != rec["recording_id"]:
                    return self._err(
                        404,
                        req_id,
                        ErrorCode.RECORDING_NOT_FOUND.value,
                        f"Recording {requested_id!r} not found.",
                    )
                self.active_recording = None
                receipt = {
                    "recording_id": rec["recording_id"],
                    "path": rec["path"],
                    "events_path": rec["events_path"],
                    "status": "stopped",
                    "duration_s": 4.2,
                    "frame_count": 126,
                    "measured_fps": 30.0,
                    "bytes": 2_097_152,
                    "width": rec["width"],
                    "height": rec["height"],
                    "codec": "h264",
                    "dropped_secure_frames": self.dropped_secure_frames_on_stop,
                    "event_count": self.event_count_on_stop,
                    "capture_bounds": rec["capture_bounds"],
                    "backing_scale": rec["backing_scale"],
                }
                self.last_stopped = receipt
                return self._ok(req_id, receipt)
            if self.unconsumed_stopped is not None:
                if requested_id is None or requested_id == self.unconsumed_stopped["recording_id"]:
                    receipt = self.unconsumed_stopped
                    self.unconsumed_stopped = None
                    self.last_stopped = receipt
                    return self._ok(req_id, receipt)
            return self._err(
                404,
                req_id,
                ErrorCode.RECORDING_NOT_FOUND.value,
                "No active or unconsumed computer screen recording found.",
            )

        return super()._dispatch(path, env)


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    cfg = tmp_path / "config"
    cfg.mkdir(parents=True, exist_ok=True)
    work = tmp_path / "workspace"
    work.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    return cfg, work


@pytest.fixture()
def recording_host(isolated_env: tuple[Path, Path]):
    cfg, _ = isolated_env
    host = RecordingMockHost(cfg, advertise_recording=True)
    try:
        yield host
    finally:
        host.close()


# ---------------------------------------------------------------------------
# Path validation tests
# ---------------------------------------------------------------------------


def test_resolve_recording_path_auto_generated_under_config_dir(
    isolated_env: tuple[Path, Path],
) -> None:
    cfg, work = isolated_env
    for raw in (None, "", "   "):
        resolved = resolve_recording_path(raw, cwd=work, config_dir=cfg, session_id="sess1234")
        assert resolved.is_absolute()
        assert resolved.suffix == ".mp4"
        assert resolved.name.startswith("computer-")
        assert resolved.parent == (cfg / COMPUTER_RECORDINGS_DIRNAME).resolve()
        mode = stat.S_IMODE(resolved.parent.stat().st_mode)
        assert mode == 0o700
        assert not resolved.exists()


def test_resolve_recording_path_auto_generated_rejects_symlinked_recordings_dir(
    isolated_env: tuple[Path, Path],
) -> None:
    cfg, work = isolated_env
    real_target = work / "elsewhere"
    real_target.mkdir()
    (cfg / COMPUTER_RECORDINGS_DIRNAME).symlink_to(real_target)
    with pytest.raises(ValueError, match="symlink"):
        resolve_recording_path(None, cwd=work, config_dir=cfg, session_id="sess1234")


def test_resolve_recording_path_explicit_valid_and_relative(
    isolated_env: tuple[Path, Path],
) -> None:
    cfg, work = isolated_env
    sub = work / "clips"
    sub.mkdir()

    rel = resolve_recording_path("clips/demo.mp4", cwd=work, config_dir=cfg, session_id="sess1234")
    assert rel == (sub / "demo.mp4").resolve()

    abs_p = resolve_recording_path(
        str(sub / "abs-demo.MP4"), cwd=work, config_dir=cfg, session_id="sess1234"
    )
    assert abs_p == (sub / "abs-demo.MP4").resolve()


def test_resolve_recording_path_allows_own_scratchpad_only(
    isolated_env: tuple[Path, Path],
) -> None:
    cfg, work = isolated_env
    own_pad = cfg / "sessions" / "abc123456789" / "scratchpad"
    own_pad.mkdir(parents=True)
    other_pad = cfg / "sessions" / "other9999999" / "scratchpad"
    other_pad.mkdir(parents=True)

    # Own session scratchpad is permitted
    ok = resolve_recording_path(
        str(own_pad / "demo.mp4"),
        cwd=work,
        config_dir=cfg,
        session_id="abc123456789",
    )
    assert ok == (own_pad / "demo.mp4").resolve()

    # Foreign session scratchpad is refused
    with pytest.raises(ValueError, match="config directory"):
        resolve_recording_path(
            str(other_pad / "demo.mp4"),
            cwd=work,
            config_dir=cfg,
            session_id="abc123456789",
        )

    # Session directory outside scratchpad/ is refused
    with pytest.raises(ValueError, match="config directory"):
        resolve_recording_path(
            str(cfg / "sessions" / "abc123456789" / "demo.mp4"),
            cwd=work,
            config_dir=cfg,
            session_id="abc123456789",
        )

    # Config root itself is refused
    with pytest.raises(ValueError, match="config directory"):
        resolve_recording_path(
            str(cfg / "config-escape.mp4"),
            cwd=work,
            config_dir=cfg,
            session_id="abc123456789",
        )

    # Missing or malformed session_id never unlocks any scratchpad
    for bad_sid in (None, "", "../abc123456789", "abc/def"):
        with pytest.raises(ValueError, match="config directory"):
            resolve_recording_path(
                str(own_pad / "demo.mp4"),
                cwd=work,
                config_dir=cfg,
                session_id=bad_sid,
            )


def test_resolve_recording_path_rejects_bad_extensions_schemes_and_traversal(
    isolated_env: tuple[Path, Path],
) -> None:
    cfg, work = isolated_env

    for bad in (
        "demo.mov",
        "demo.avi",
        "demo",
        ".mp4",
        "dir/.mp4",
        "..mp4",
        "...mp4",
        "dir/..mp4",
        "dir/...mp4",
    ):
        with pytest.raises(ValueError, match=r"\.mp4|stem"):
            resolve_recording_path(bad, cwd=work, config_dir=cfg, session_id="sess1")

    for bad_stem in ("..mp4", "...mp4"):
        with pytest.raises(ValueError, match="stem"):
            validate_record_start_args(path=work / bad_stem)

    for scheme in ("file:///tmp/demo.mp4", "scratchpad://demo.mp4", "https://example.com/a.mp4"):
        with pytest.raises(ValueError, match="URL scheme"):
            resolve_recording_path(scheme, cwd=work, config_dir=cfg, session_id="sess1")

    for traversal in ("../escape.mp4", "sub/../escape.mp4", str(work / ".." / "escape.mp4")):
        with pytest.raises(ValueError, match=r"\.\."):
            resolve_recording_path(traversal, cwd=work, config_dir=cfg, session_id="sess1")

    with pytest.raises(ValueError, match="control"):
        resolve_recording_path("bad\x00name.mp4", cwd=work, config_dir=cfg, session_id="sess1")


def test_resolve_recording_path_rejects_existing_files_and_sidecars(
    isolated_env: tuple[Path, Path],
) -> None:
    cfg, work = isolated_env
    existing = work / "already.mp4"
    existing.write_bytes(b"ftyp")
    with pytest.raises(ValueError, match="already exists"):
        resolve_recording_path(str(existing), cwd=work, config_dir=cfg, session_id="sess1")

    # Existing sidecar refused when check_sidecar=True, permitted when False
    sidecar = work / "has-events.events.jsonl"
    sidecar.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sidecar already exists"):
        resolve_recording_path(
            str(work / "has-events.mp4"),
            cwd=work,
            config_dir=cfg,
            session_id="sess1",
            check_sidecar=True,
        )
    allowed = resolve_recording_path(
        str(work / "has-events.mp4"),
        cwd=work,
        config_dir=cfg,
        session_id="sess1",
        check_sidecar=False,
    )
    assert allowed == (work / "has-events.mp4").resolve()


def test_resolve_recording_path_rejects_symlinks_on_target_parent_ancestor_and_sidecar(
    isolated_env: tuple[Path, Path],
) -> None:
    cfg, work = isolated_env
    real_dir = work / "real"
    real_dir.mkdir()
    real_nested = real_dir / "nested"
    real_nested.mkdir()

    # Live symlink target
    real_file = real_dir / "target.mp4"
    real_file.write_bytes(b"x")
    link_file = work / "live-link.mp4"
    link_file.symlink_to(real_file)
    with pytest.raises(ValueError, match="symlink"):
        resolve_recording_path(str(link_file), cwd=work, config_dir=cfg, session_id="sess1")

    # Dangling symlink target
    dangling = work / "dangling-link.mp4"
    dangling.symlink_to(work / "nonexistent.mp4")
    with pytest.raises(ValueError, match="symlink"):
        resolve_recording_path(str(dangling), cwd=work, config_dir=cfg, session_id="sess1")

    # Symlinked parent directory
    link_dir = work / "link-dir"
    link_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        resolve_recording_path(
            str(link_dir / "demo.mp4"), cwd=work, config_dir=cfg, session_id="sess1"
        )

    # Symlinked ancestor directory
    with pytest.raises(ValueError, match="symlink"):
        resolve_recording_path(
            str(link_dir / "nested" / "demo.mp4"), cwd=work, config_dir=cfg, session_id="sess1"
        )

    # Symlinked sidecar
    sidecar_link = work / "sidecar-link.events.jsonl"
    sidecar_link.symlink_to(work / "nonexistent.jsonl")
    with pytest.raises(ValueError, match="symlink"):
        resolve_recording_path(
            str(work / "sidecar-link.mp4"), cwd=work, config_dir=cfg, session_id="sess1"
        )


def test_resolve_recording_path_rejects_missing_or_unwritable_parent(
    isolated_env: tuple[Path, Path],
) -> None:
    cfg, work = isolated_env
    with pytest.raises(ValueError, match="does not exist"):
        resolve_recording_path(
            str(work / "missing" / "demo.mp4"), cwd=work, config_dir=cfg, session_id="sess1"
        )

    if os.geteuid() != 0:
        readonly = work / "readonly"
        readonly.mkdir()
        os.chmod(readonly, 0o500)
        try:
            with pytest.raises(ValueError, match="not writable"):
                resolve_recording_path(
                    str(readonly / "demo.mp4"), cwd=work, config_dir=cfg, session_id="sess1"
                )
        finally:
            os.chmod(readonly, 0o700)


def test_resolve_recording_path_rejects_credential_paths(
    isolated_env: tuple[Path, Path],
) -> None:
    cfg, work = isolated_env
    ssh_dir = work / ".ssh"
    ssh_dir.mkdir()
    secrets_dir = work / "secrets"
    secrets_dir.mkdir()
    pad_secrets = cfg / "sessions" / "sess1" / "scratchpad" / "secrets"
    pad_secrets.mkdir(parents=True)

    for bad_path in (
        ssh_dir / "demo.mp4",
        secrets_dir / "demo.mp4",
        work / "id_rsa.mp4",
        work / ".env.mp4",
        pad_secrets / "demo.mp4",
    ):
        with pytest.raises(ValueError, match="refused"):
            resolve_recording_path(str(bad_path), cwd=work, config_dir=cfg, session_id="sess1")


# ---------------------------------------------------------------------------
# Parameter & wire model validation tests
# ---------------------------------------------------------------------------


def test_validate_record_start_args_defaults_and_bounds(tmp_path: Path) -> None:
    from local_operator.computer_use.recording import validate_record_start_options
    from local_operator.computer_use.tool import ComputerParams

    assert RECORD_DEFAULT_TIMEOUT_S == 300
    assert validate_record_start_options()["timeout_s"] == 300
    assert "default 300" in (ComputerParams.model_fields["timeout_s"].description or "")

    assert RECORD_DEFAULT_MAX_BYTES == 192 * 1024 * 1024
    assert validate_record_start_options()["max_bytes"] == 192 * 1024 * 1024
    assert "default 192 MiB" in (ComputerParams.model_fields["max_bytes"].description or "")
    guide_path = (
        Path(__file__).resolve().parents[3] / "local_operator" / "guides" / "computer" / "GUIDE.md"
    )
    assert "default 192 MiB" in guide_path.read_text(encoding="utf-8")

    out = tmp_path / "demo.mp4"

    # Default display scope when neither app_id nor window_id provided
    disp = validate_record_start_args(path=out)
    assert disp == {
        "path": str(out),
        "scope": "display",
        "app_id": None,
        "window_id": None,
        "fps": RECORD_DEFAULT_FPS,
        "max_width": RECORD_DEFAULT_MAX_WIDTH,
        "show_cursor": True,
        "timeout_s": RECORD_DEFAULT_TIMEOUT_S,
        "max_bytes": RECORD_DEFAULT_MAX_BYTES,
        "record_events": True,
    }

    # Default window scope when app_id or window_id is provided
    win = validate_record_start_args(path=out, app_id="com.example.Notes")
    assert win["scope"] == "window"
    assert win["app_id"] == "com.example.Notes"

    win_by_id = validate_record_start_args(path=out, window_id="w42")
    assert win_by_id["scope"] == "window"
    assert win_by_id["window_id"] == "w42"

    # Extreme valid bounds
    lo = validate_record_start_args(
        path=out,
        fps=RECORD_MIN_FPS,
        max_width=RECORD_MIN_WIDTH,
        timeout_s=RECORD_MIN_TIMEOUT_S,
        max_bytes=RECORD_MIN_BYTES,
        show_cursor=False,
        record_events=False,
    )
    assert lo["fps"] == 5
    assert lo["max_width"] == 480
    assert lo["timeout_s"] == 1
    assert lo["max_bytes"] == 1 * 1024 * 1024
    assert lo["show_cursor"] is False
    assert lo["record_events"] is False

    hi = validate_record_start_args(
        path=out,
        fps=RECORD_MAX_FPS,
        max_width=RECORD_MAX_WIDTH,
        timeout_s=RECORD_MAX_TIMEOUT_S,
        max_bytes=RECORD_MAX_BYTES,
    )
    assert hi["fps"] == 60
    assert hi["max_width"] == 3840
    assert hi["timeout_s"] == 600
    assert hi["max_bytes"] == 256 * 1024 * 1024


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"fps": 4}, "fps"),
        ({"fps": 61}, "fps"),
        ({"fps": True}, "fps"),
        ({"max_width": 478}, "max_width"),
        ({"max_width": 3842}, "max_width"),
        ({"max_width": 1921}, "even"),
        ({"max_width": False}, "max_width"),
        ({"timeout_s": 0}, "timeout_s"),
        ({"timeout_s": 601}, "timeout_s"),
        ({"timeout_s": True}, "timeout_s"),
        ({"max_bytes": RECORD_MIN_BYTES - 1}, "max_bytes"),
        ({"max_bytes": RECORD_MAX_BYTES + 1}, "max_bytes"),
        ({"max_bytes": True}, "max_bytes"),
        ({"scope": "window"}, "requires app_id or window_id"),
        ({"scope": "display", "app_id": "com.example.Notes"}, "cannot be combined"),
        ({"scope": "display", "window_id": "w1"}, "cannot be combined"),
        ({"scope": "region"}, "scope"),
        ({"app_id": "   "}, "app_id"),
        ({"app_id": "com.bad\x00app"}, "app_id"),
        ({"window_id": "  "}, "window_id"),
        ({"show_cursor": "yes"}, "show_cursor"),
        ({"record_events": 1}, "record_events"),
    ],
)
def test_validate_record_start_args_rejects_invalid_inputs(
    tmp_path: Path, kwargs: dict[str, Any], pattern: str
) -> None:
    with pytest.raises(ValueError, match=pattern):
        validate_record_start_args(path=tmp_path / "demo.mp4", **kwargs)


def test_recording_wire_models_enforce_contract() -> None:
    start = RecordStartResult(
        recording_id="rec-1",
        path="/tmp/demo.mp4",
        events_path="/tmp/demo.events.jsonl",
        scope="window",
        app_id="com.example.Notes",
        window_id="w1",
        width=1280,
        height=720,
        fps=30,
        show_cursor=True,
        timeout_s=120,
        max_bytes=67_108_864,
        started_at=1700000000.0,
        capture_bounds=Rect(x=10, y=20, width=640, height=360),
        backing_scale=2.0,
    )
    assert "rec-1" in format_record_start_result(start)
    assert "/tmp/demo.events.jsonl" in format_record_start_result(start)

    # Odd width rejected on RecordStartResult
    with pytest.raises(ValidationError):
        RecordStartResult.model_validate({**start.model_dump(), "width": 1281})

    # Extra unknown field rejected
    with pytest.raises(ValidationError):
        RecordStartResult.model_validate({**start.model_dump(), "unexpected": 1})

    stop = RecordStopResult(
        recording_id="rec-1",
        path="/tmp/demo.mp4",
        events_path="/tmp/demo.events.jsonl",
        status="timed_out",
        duration_s=120.0,
        frame_count=3600,
        measured_fps=30.0,
        bytes=10_485_760,
        width=1280,
        height=720,
        codec="h264",
        dropped_secure_frames=4,
        event_count=12,
        capture_bounds=Rect(x=10, y=20, width=640, height=360),
        backing_scale=2.0,
    )
    stop_text = format_record_stop_result(stop)
    assert "dropped_secure_frames=4" in stop_text
    assert "timed_out" in stop_text

    status = RecordStatusResult(active=False, last_stopped=stop)
    status_text = format_record_status_result(status)
    assert "Last recording ended (timed_out):" in status_text
    assert "op='record_stop'" in status_text

    for auto_status in ("max_bytes", "secure_input_stopped", "stream_error"):
        auto_stop = stop.model_copy(update={"status": auto_status})
        text = format_record_status_result(RecordStatusResult(active=False, last_stopped=auto_stop))
        assert f"Last recording ended ({auto_status}):" in text
        assert "op='record_stop'" in text

    explicit_stop = stop.model_copy(update={"status": "stopped"})
    explicit_text = format_record_status_result(
        RecordStatusResult(active=False, last_stopped=explicit_stop)
    )
    assert "Last stopped recording:" in explicit_text
    assert "record_stop" not in explicit_text
    assert "Unconsumed receipt" not in explicit_text

    assert format_record_status_result(RecordStatusResult(active=False)) == (
        "No active computer recording."
    )


# ---------------------------------------------------------------------------
# Backend capability gating & mutating-endpoint classification
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_backend_rejects_when_screen_recording_capability_absent(
    isolated_env: tuple[Path, Path],
) -> None:
    cfg, work = isolated_env
    host = RecordingMockHost(cfg, advertise_recording=False)
    client = ComputerHostClient(cfg)
    try:
        for call in (
            client.record_start(
                path=str(work / "demo.mp4"),
                scope="display",
                session_id="sess-cap",
            ),
            client.record_stop(session_id="sess-cap"),
            client.record_status(session_id="sess-cap"),
        ):
            with pytest.raises(ComputerHostError) as exc_info:
                await call
            assert exc_info.value.code == ErrorCode.CAPABILITY_UNSUPPORTED.value
            assert "screen_recording_video" in exc_info.value.message

        # Never dispatched /record/* when capability was missing
        assert [req["path"] for req in host.requests] == ["/status", "/status", "/status"]
    finally:
        await client.aclose()
        host.close()


def test_mutating_endpoints_include_record_start_and_stop_only() -> None:
    assert "/record/start" in _MUTATING_ENDPOINTS
    assert "/record/stop" in _MUTATING_ENDPOINTS
    assert "/record/status" not in _MUTATING_ENDPOINTS


# ---------------------------------------------------------------------------
# Tool approval tier, READ_ONLY_OPS, worker restriction, policy, and E2E ops
# ---------------------------------------------------------------------------


def test_record_ops_tier_and_read_only_classification() -> None:
    assert "record_status" in READ_ONLY_OPS
    assert "record_start" not in READ_ONLY_OPS
    assert "record_stop" not in READ_ONLY_OPS

    assert _computer_tier_for({"op": "record_status"}) == "read"
    assert _computer_tier_for({"op": "record_start"}) == "write"
    assert _computer_tier_for({"op": "record_stop"}) == "write"

    # Workers remain restricted to WORKER_ALLOWED_COMPUTER_OPS (no recording ops)
    assert "record_start" not in WORKER_ALLOWED_COMPUTER_OPS
    assert "record_stop" not in WORKER_ALLOWED_COMPUTER_OPS
    assert "record_status" not in WORKER_ALLOWED_COMPUTER_OPS


@pytest.mark.asyncio
async def test_record_start_policy_refusals_happen_before_host_rpc(
    recording_host: RecordingMockHost,
    isolated_env: tuple[Path, Path],
) -> None:
    cfg, work = isolated_env
    policy = ComputerPolicyStore(cfg)
    policy.block_app("com.example.BlockedApp", authority="operator_ui")

    controller = ComputerUseWorkerController(session_id="sess-pol", config_dir=cfg)
    ctx = ToolContext(session_id="sess-pol", cwd=str(work), memory_config_dir=str(cfg))
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None

    try:
        # Hard-denied system security surface
        res_hard = await tool.execute(
            "tc-1",
            {
                "op": "record_start",
                "app_id": "com.apple.securityagent",
                "path": str(work / "hard.mp4"),
            },
            None,
            None,
            ctx,
        )
        assert res_hard.is_error
        assert res_hard.details is not None
        assert res_hard.details["code"] == ErrorCode.HARD_DENIED_SURFACE.value

        # Hard-denied password manager
        res_pw = await tool.execute(
            "tc-2",
            {
                "op": "record_start",
                "app_id": "com.1password.1password",
                "path": str(work / "pw.mp4"),
            },
            None,
            None,
            ctx,
        )
        assert res_pw.is_error
        assert res_pw.details is not None
        assert res_pw.details["code"] == ErrorCode.HARD_DENIED_SURFACE.value

        # User-blocked app
        res_blocked = await tool.execute(
            "tc-3",
            {
                "op": "record_start",
                "app_id": "com.example.BlockedApp",
                "path": str(work / "blocked.mp4"),
            },
            None,
            None,
            ctx,
        )
        assert res_blocked.is_error
        assert res_blocked.details is not None
        assert res_blocked.details["code"] == ErrorCode.POLICY_DENIED.value
        assert res_blocked.details["details"]["blocked_by_user"] is True

        # Narrowed app_ids refuses other app_id AND display scope
        res_narrow_app = await tool.execute(
            "tc-4",
            {
                "op": "record_start",
                "app_id": "com.example.Other",
                "app_ids": ["com.example.Notes"],
                "path": str(work / "narrow.mp4"),
            },
            None,
            None,
            ctx,
        )
        assert res_narrow_app.is_error
        assert res_narrow_app.details is not None
        assert res_narrow_app.details["code"] == ErrorCode.POLICY_DENIED.value

        res_narrow_disp = await tool.execute(
            "tc-5",
            {
                "op": "record_start",
                "scope": "display",
                "app_ids": ["com.example.Notes"],
                "path": str(work / "narrow-disp.mp4"),
            },
            None,
            None,
            ctx,
        )
        assert res_narrow_disp.is_error
        assert res_narrow_disp.details is not None
        assert res_narrow_disp.details["code"] == ErrorCode.POLICY_DENIED.value

        # Narrowed app_ids also refuses window_id-only call (app_id omitted)
        res_narrow_win = await tool.execute(
            "tc-6",
            {
                "op": "record_start",
                "scope": "window",
                "window_id": "w1",
                "app_ids": ["com.example.Notes"],
            },
            None,
            None,
            ctx,
        )
        assert res_narrow_win.is_error
        assert res_narrow_win.details is not None
        assert res_narrow_win.details["code"] == ErrorCode.POLICY_DENIED.value

        # Policy refusal with omitted path leaves zero filesystem side effects
        res_hard_nopath = await tool.execute(
            "tc-7",
            {
                "op": "record_start",
                "app_id": "com.apple.securityagent",
            },
            None,
            None,
            ctx,
        )
        assert res_hard_nopath.is_error
        assert res_hard_nopath.details is not None
        assert res_hard_nopath.details["code"] == ErrorCode.HARD_DENIED_SURFACE.value
        assert not (cfg / COMPUTER_RECORDINGS_DIRNAME).exists()

        # Zero RPCs ever hit the companion host
        assert recording_host.requests == []
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_record_permission_denied_produces_screen_recording_handoff(
    recording_host: RecordingMockHost,
    isolated_env: tuple[Path, Path],
) -> None:
    cfg, work = isolated_env
    recording_host.next_record_start_error = (
        403,
        ErrorCode.PERMISSION_DENIED.value,
        "Screen Recording permission not granted.",
        {},
    )
    controller = ComputerUseWorkerController(session_id="sess-perm", config_dir=cfg)
    ctx = ToolContext(session_id="sess-perm", cwd=str(work), memory_config_dir=str(cfg))
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None

    try:
        res = await tool.execute(
            "tc-perm",
            {"op": "record_start", "path": str(work / "perm.mp4")},
            None,
            None,
            ctx,
        )
        assert res.is_error
        assert res.details is not None
        assert res.details["code"] == ErrorCode.PERMISSION_DENIED.value
        handoff = res.details.get("permission_handoff")
        assert handoff is not None
        assert handoff["missing_permissions"] == ["screen_recording"]
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_record_lifecycle_end_to_end_alongside_active_input_lease(
    recording_host: RecordingMockHost,
    isolated_env: tuple[Path, Path],
) -> None:
    cfg, work = isolated_env
    controller = ComputerUseWorkerController(session_id="sess-e2e", config_dir=cfg)
    ctx = ToolContext(session_id="sess-e2e", cwd=str(work), memory_config_dir=str(cfg))
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None

    try:
        # Acquire an input lease on a specific window first to confirm recording
        # stays independent and bind_lease() does not leak window_id into display recording.
        lease_res = await tool.execute(
            "tc-lease",
            {
                "op": "lease_acquire",
                "lease_mode": "input",
                "app_id": "com.example.Notes",
                "window_id": "w1",
            },
            None,
            None,
            ctx,
        )
        assert not lease_res.is_error, lease_res.text
        assert controller.direct_lease is not None

        # Initial status: idle
        idle_res = await tool.execute("tc-s0", {"op": "record_status"}, None, None, ctx)
        assert not idle_res.is_error, idle_res.text
        assert idle_res.details is not None
        assert idle_res.details["active"] is False
        assert "No active computer recording." in idle_res.text

        # Start display recording with auto-generated path alongside active input lease
        start_res = await tool.execute(
            "tc-start",
            {
                "op": "record_start",
                "fps": 24,
                "max_width": 1280,
                "show_cursor": True,
                "timeout_s": 60,
                "max_bytes": 16 * 1024 * 1024,
                "record_events": True,
            },
            None,
            None,
            ctx,
        )
        assert not start_res.is_error, start_res.text
        assert start_res.details is not None
        assert start_res.details["scope"] == "display"
        assert start_res.details["app_id"] is None
        assert start_res.details["window_id"] is None
        assert start_res.details["fps"] == 24
        expected_rec_dir = str((cfg / COMPUTER_RECORDINGS_DIRNAME).resolve())
        assert start_res.details["path"].startswith(expected_rec_dir)
        assert start_res.details["events_path"].endswith(".events.jsonl")
        rec_id = start_res.details["recording_id"]

        # Lease is still intact!
        assert controller.direct_lease is not None

        # Duplicate record_start while active surfaces host 409 recording_active
        dup_res = await tool.execute("tc-dup", {"op": "record_start"}, None, None, ctx)
        assert dup_res.is_error
        assert dup_res.details is not None
        assert dup_res.details["code"] == ErrorCode.RECORDING_ACTIVE.value

        # Active status
        active_res = await tool.execute("tc-s1", {"op": "record_status"}, None, None, ctx)
        assert not active_res.is_error, active_res.text
        assert active_res.details is not None
        assert active_res.details["active"] is True
        assert active_res.details["recording_id"] == rec_id
        assert "active" in active_res.text.lower()

        # Stop recording
        recording_host.dropped_secure_frames_on_stop = 3
        stop_res = await tool.execute(
            "tc-stop",
            {"op": "record_stop", "recording_id": rec_id},
            None,
            None,
            ctx,
        )
        assert not stop_res.is_error, stop_res.text
        assert stop_res.details is not None
        assert stop_res.details["recording_id"] == rec_id
        assert stop_res.details["status"] == "stopped"
        assert stop_res.details["codec"] == "h264"
        assert stop_res.details["dropped_secure_frames"] == 3
        assert "dropped_secure_frames=3" in stop_res.text

        # Status after explicit stop retains last_stopped neutrally without prompting record_stop
        after_stop_status = await tool.execute("tc-s2", {"op": "record_status"}, None, None, ctx)
        assert not after_stop_status.is_error
        assert after_stop_status.details is not None
        assert after_stop_status.details["active"] is False
        assert after_stop_status.details["last_stopped"]["status"] == "stopped"
        assert "Last stopped recording:" in after_stop_status.text
        assert "record_stop" not in after_stop_status.text

        # Second stop returns 404 recording_not_found
        stop_again = await tool.execute("tc-stop2", {"op": "record_stop"}, None, None, ctx)
        assert stop_again.is_error
        assert stop_again.details is not None
        assert stop_again.details["code"] == ErrorCode.RECORDING_NOT_FOUND.value

        # Auto-stopped unconsumed receipt flow
        recording_host.unconsumed_stopped = {
            "recording_id": "rec-auto",
            "path": str(work / "auto.mp4"),
            "events_path": str(work / "auto.events.jsonl"),
            "status": "max_bytes",
            "duration_s": 55.0,
            "frame_count": 1650,
            "measured_fps": 30.0,
            "bytes": 67_108_864,
            "width": 1600,
            "height": 1000,
            "codec": "h264",
            "dropped_secure_frames": 0,
            "event_count": 18,
            "capture_bounds": {"x": 0.0, "y": 0.0, "width": 1600.0, "height": 1000.0},
            "backing_scale": 2.0,
        }
        status_auto = await tool.execute("tc-s-auto", {"op": "record_status"}, None, None, ctx)
        assert not status_auto.is_error
        assert status_auto.details is not None
        assert status_auto.details["active"] is False
        assert status_auto.details["last_stopped"]["recording_id"] == "rec-auto"
        assert "Last recording ended (max_bytes):" in status_auto.text
        assert "op='record_stop'" in status_auto.text

        collect_res = await tool.execute("tc-collect", {"op": "record_stop"}, None, None, ctx)
        assert not collect_res.is_error
        assert collect_res.details is not None
        assert collect_res.details["recording_id"] == "rec-auto"
        assert collect_res.details["status"] == "max_bytes"

        # Consumed receipt is gone
        collect_again = await tool.execute("tc-collect2", {"op": "record_stop"}, None, None, ctx)
        assert collect_again.is_error
        assert collect_again.details is not None
        assert collect_again.details["code"] == ErrorCode.RECORDING_NOT_FOUND.value
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_record_ops_blocked_in_worker_mode(
    recording_host: RecordingMockHost,
    isolated_env: tuple[Path, Path],
) -> None:
    cfg, work = isolated_env
    controller = ComputerUseWorkerController(session_id="sess-w", config_dir=cfg)
    ctx = ToolContext(session_id="sess-w", cwd=str(work), memory_config_dir=str(cfg))
    worker_record = ComputerUseWorkerRecord(
        worker_id="w-1",
        session_id="sess-w",
        goal="test",
        trajectory=TrajectoryStore(cfg / "traj", worker_id="w-1", session_id="sess-w"),
    )
    tool = build_computer_tool(
        ctx,
        worker_mode=True,
        worker_record=worker_record,
        controller_override=controller,
    )
    assert tool is not None
    try:
        for op in ("record_start", "record_stop", "record_status"):
            res = await tool.execute("tc-w", {"op": op}, None, None, ctx)
            assert res.is_error
            assert res.details is not None
            assert res.details["code"] == ErrorCode.POLICY_DENIED.value
        assert recording_host.requests == []
    finally:
        await controller.dispose()


# ---------------------------------------------------------------------------
# Wave 1 remediation regression tests (M1-M4, m1-m4)
# ---------------------------------------------------------------------------


def test_resolve_recording_path_refuses_foreign_global_config_dir_scratchpad(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M3: Redirected config_dir never allows writing into default_config_dir() scratchpad."""
    global_cfg = tmp_path / "global_cfg"
    isolated_cfg = tmp_path / "isolated_cfg"
    work = tmp_path / "work"
    sid = "sess12345678"
    global_pad = global_cfg / "sessions" / sid / "scratchpad"
    isolated_pad = isolated_cfg / "sessions" / sid / "scratchpad"
    for d in (global_pad, isolated_pad, work):
        d.mkdir(parents=True)

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(global_cfg))

    # Active config_dir's own scratchpad is permitted
    ok = resolve_recording_path(
        str(isolated_pad / "ok.mp4"),
        cwd=work,
        config_dir=isolated_cfg,
        session_id=sid,
    )
    assert ok == (isolated_pad / "ok.mp4").resolve()

    # Foreign default_config_dir() scratchpad with matching session_id is refused
    with pytest.raises(ValueError, match="config directory"):
        resolve_recording_path(
            str(global_pad / "cross-cfg.mp4"),
            cwd=work,
            config_dir=isolated_cfg,
            session_id=sid,
        )


@pytest.mark.asyncio
async def test_default_recording_dir_symlink_ancestor_and_os_errors_fail_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M4: Symlinked ancestor, non-dir collision, and permission errors never crash tool."""
    work = tmp_path / "work"
    work.mkdir()

    # 1. Symlinked ancestor above config_dir
    real_parent = tmp_path / "real_parent"
    real_parent.mkdir()
    link_parent = tmp_path / "link_parent"
    link_parent.symlink_to(real_parent)
    cfg_via_link = link_parent / "nested_cfg"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg_via_link))

    with pytest.raises(ValueError, match="symlink"):
        resolve_recording_path(None, cwd=work, config_dir=cfg_via_link, session_id="sess-m4")
    assert not (real_parent / "nested_cfg" / COMPUTER_RECORDINGS_DIRNAME).exists()

    # 2. Regular file colliding with <cfg_dir>/computer-recordings
    cfg_file_collision = tmp_path / "cfg_file"
    cfg_file_collision.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg_file_collision))
    host_file = RecordingMockHost(cfg_file_collision, advertise_recording=True)
    controller_file = ComputerUseWorkerController(
        session_id="sess-m4-file", config_dir=cfg_file_collision
    )
    ctx_file = ToolContext(
        session_id="sess-m4-file", cwd=str(work), memory_config_dir=str(cfg_file_collision)
    )
    tool_file = build_computer_tool(ctx_file, controller_override=controller_file)
    assert tool_file is not None
    try:
        (cfg_file_collision / COMPUTER_RECORDINGS_DIRNAME).write_text("not a dir", encoding="utf-8")
        with pytest.raises(ValueError, match="not a directory"):
            resolve_recording_path(
                None, cwd=work, config_dir=cfg_file_collision, session_id="sess-m4-file"
            )
        res_file = await tool_file.execute(
            "tc-m4-file", {"op": "record_start"}, None, None, ctx_file
        )
        assert res_file.is_error
        assert res_file.details is not None
        assert res_file.details["code"] == ErrorCode.INVALID_REQUEST.value
        assert host_file.requests == []
    finally:
        await controller_file.dispose()
        host_file.close()

    # 3. Read-only config_dir (0o500) converts PermissionError into structured ToolResult error
    if os.geteuid() != 0:
        cfg_ro = tmp_path / "cfg_ro"
        cfg_ro.mkdir()
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg_ro))
        host_ro = RecordingMockHost(cfg_ro, advertise_recording=True)
        controller_ro = ComputerUseWorkerController(session_id="sess-m4-ro", config_dir=cfg_ro)
        ctx_ro = ToolContext(session_id="sess-m4-ro", cwd=str(work), memory_config_dir=str(cfg_ro))
        tool_ro = build_computer_tool(ctx_ro, controller_override=controller_ro)
        assert tool_ro is not None
        os.chmod(cfg_ro, 0o500)
        try:
            with pytest.raises(ValueError, match="Could not prepare recordings directory"):
                resolve_recording_path(None, cwd=work, config_dir=cfg_ro, session_id="sess-m4-ro")
            res_ro = await tool_ro.execute("tc-m4-ro", {"op": "record_start"}, None, None, ctx_ro)
            assert res_ro.is_error
            assert res_ro.details is not None
            assert res_ro.details["code"] == ErrorCode.INVALID_REQUEST.value
            assert [req["path"] for req in host_ro.requests] == ["/status"]
        finally:
            os.chmod(cfg_ro, 0o700)
            await controller_ro.dispose()
            host_ro.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("policy_mode", ["corrupt", "symlink"])
async def test_record_start_fails_closed_on_bad_policy_when_app_id_omitted(
    recording_host: RecordingMockHost,
    isolated_env: tuple[Path, Path],
    policy_mode: str,
) -> None:
    """M1: Corrupt or symlinked computer-use-policy.json fails closed without app_id."""
    cfg, work = isolated_env
    policy_path = cfg / "computer-use-policy.json"
    if policy_mode == "corrupt":
        policy_path.write_text("{corrupt json", encoding="utf-8")
    else:
        target = work / "real-policy.json"
        target.write_text('{"version": 2, "blocked_apps": []}\n', encoding="utf-8")
        policy_path.symlink_to(target)

    controller = ComputerUseWorkerController(session_id="sess-m1", config_dir=cfg)
    ctx = ToolContext(session_id="sess-m1", cwd=str(work), memory_config_dir=str(cfg))
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None
    try:
        for call_args in (
            {"op": "record_start"},
            {"op": "record_start", "scope": "window", "window_id": "w1"},
        ):
            res = await tool.execute("tc-m1", call_args, None, None, ctx)
            assert res.is_error
            assert res.details is not None
            assert res.details["code"] == ErrorCode.POLICY_DENIED.value
        assert not (cfg / COMPUTER_RECORDINGS_DIRNAME).exists()
        assert recording_host.requests == []
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_record_start_enforces_confinement_root_when_path_omitted(
    recording_host: RecordingMockHost,
    isolated_env: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """M2: Session confinement refuses omitted path when default recordings dir is outside jail."""
    cfg, work = isolated_env
    jail = tmp_path / "jail"
    jail.mkdir()

    controller = ComputerUseWorkerController(session_id="sess-m2", config_dir=cfg)
    ctx = ToolContext(
        session_id="sess-m2",
        cwd=str(jail),
        memory_config_dir=str(cfg),
        confinement_root=str(jail),
    )
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None
    try:
        # Omitted path targets <cfg>/computer-recordings outside jail -> refused before mkdir/RPC
        res_omitted = await tool.execute("tc-m2-omit", {"op": "record_start"}, None, None, ctx)
        assert res_omitted.is_error
        assert res_omitted.details is not None
        assert res_omitted.details["code"] == ErrorCode.POLICY_DENIED.value
        assert "confined" in res_omitted.text.lower()
        assert not (cfg / COMPUTER_RECORDINGS_DIRNAME).exists()

        # Explicit path outside jail -> refused
        res_ext = await tool.execute(
            "tc-m2-ext",
            {"op": "record_start", "path": str(work / "outside.mp4")},
            None,
            None,
            ctx,
        )
        assert res_ext.is_error
        assert res_ext.details is not None
        assert res_ext.details["code"] == ErrorCode.POLICY_DENIED.value
        assert recording_host.requests == []

        # Explicit path inside jail -> allowed
        res_in = await tool.execute(
            "tc-m2-in",
            {"op": "record_start", "path": str(jail / "inside.mp4")},
            None,
            None,
            ctx,
        )
        assert not res_in.is_error, res_in.text
        assert res_in.details is not None
        assert res_in.details["path"] == str((jail / "inside.mp4").resolve())
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_record_start_omitted_path_creates_no_dir_on_unsupported_host(
    isolated_env: tuple[Path, Path],
) -> None:
    """m1: Missing screen_recording_video capability leaves zero computer-recordings dir."""
    cfg, work = isolated_env
    host = RecordingMockHost(cfg, advertise_recording=False)
    controller = ComputerUseWorkerController(session_id="sess-m1-cap", config_dir=cfg)
    ctx = ToolContext(session_id="sess-m1-cap", cwd=str(work), memory_config_dir=str(cfg))
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None
    try:
        res = await tool.execute("tc-cap", {"op": "record_start"}, None, None, ctx)
        assert res.is_error
        assert res.details is not None
        assert res.details["code"] == ErrorCode.CAPABILITY_UNSUPPORTED.value
        assert not (cfg / COMPUTER_RECORDINGS_DIRNAME).exists()
        assert [req["path"] for req in host.requests] == ["/status"]
    finally:
        await controller.dispose()
        host.close()


@pytest.mark.asyncio
async def test_record_start_rejects_booleans_for_integer_fields_and_invalid_stop_id(
    recording_host: RecordingMockHost,
    isolated_env: tuple[Path, Path],
) -> None:
    """m3 & m4: Reject booleans on int recording fields and malformed recording_id on stop."""
    cfg, work = isolated_env
    controller = ComputerUseWorkerController(session_id="sess-m3m4", config_dir=cfg)
    ctx = ToolContext(session_id="sess-m3m4", cwd=str(work), memory_config_dir=str(cfg))
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None
    try:
        for field_name, bad_val in (
            ("fps", True),
            ("max_width", False),
            ("timeout_s", True),
            ("max_bytes", True),
        ):
            res = await tool.execute(
                f"tc-bool-{field_name}",
                {"op": "record_start", field_name: bad_val},
                None,
                None,
                ctx,
            )
            assert res.is_error
            assert res.details is not None
            assert res.details["code"] == ErrorCode.INVALID_REQUEST.value

        for bad_id in ("", "   ", "rec\x001", "rec\n1", "x" * 257):
            res_stop = await tool.execute(
                "tc-bad-id",
                {"op": "record_stop", "recording_id": bad_id},
                None,
                None,
                ctx,
            )
            assert res_stop.is_error
            assert res_stop.details is not None
            assert res_stop.details["code"] == ErrorCode.INVALID_REQUEST.value

        assert not (cfg / COMPUTER_RECORDINGS_DIRNAME).exists()
        assert recording_host.requests == []
    finally:
        await controller.dispose()
