"""Round 3 remediation regressions for P4 Radient Cloud runner/BFF/CLI.

Covers:
- C11 / SEC-MINOR-R3-1: uncoded/unmapped HTTP 409 on `patch_compute_mode` maps to
  `compute.next_wake` (`silent=True`) and BFF `PATCH` returns 409 JSON with
  `Cache-Control: no-store`, never `KeyError` / HTTP 500.
- C12: `lop cloud resume` shell CLI 401 / `LoginRequired` stderr names
  `lop login radient` (never the TUI slash command `/login`), for both bare and
  `cloud:` session IDs, while 402/403 refusals and `lop sessions --cloud` keep
  their existing copy.
- C13: empty bare session ID (`cloud:`) names the invalid input, not a session
  start failure.
- SEC-NIT-R3-2: `validate_cloud_server_base_url` brackets IPv6 loopback literals
  so normalized URLs round-trip through `RunnerControlClient` re-validation,
  while non-loopback numeric/lookalike hosts stay refused.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any, ClassVar

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_operator import cli
from local_operator.remote_compute import cloud_client as cc
from local_operator.remote_compute import runner as runner_mod
from local_operator.remote_compute.cloud_tiers import (
    CloudRefusalMapping,
    cloud_refusal_mapping,
)
from local_operator.remote_compute.errors import RemoteComputeError
from local_operator.remote_compute.runner import (
    RunnerBootError,
    RunnerControlClient,
    validate_cloud_server_base_url,
)
from local_operator.server.desktop import require_desktop
from local_operator.server.routes import desktop_cloud_sessions as bff
from local_operator.server.utils import cloud_facade as cf
from local_operator.tunnels.errors import LoginRequired

CLI_SIGN_IN_COPY = "Sign in with Radient to run on Radient Cloud. Run lop login radient to sign in."
SESSIONS_LIST_SIGN_IN_COPY = "Sign in with Radient to list Radient Cloud sessions."


class _PatchFakeClient:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.seen: list[tuple[str, dict[str, Any]]] = []

    async def get_session(self, session_id: str) -> dict[str, Any]:
        return {"session_id": session_id}

    async def patch_session(self, bare: str, **kw: Any) -> dict[str, Any]:
        self.seen.append((bare, kw))
        raise self.exc

    async def steer(self, bare: str, text: str, **kw: Any) -> dict[str, Any]:
        self.seen.append((bare, {"text": text, **kw}))
        raise self.exc

    async def aclose(self) -> None:
        return None


def _bff_client(monkeypatch: pytest.MonkeyPatch, exc: BaseException) -> TestClient:
    fake = _PatchFakeClient(exc)
    login = cf.CloudLogin(1, "fixture", "generation", "https://api.radienthq.com")
    monkeypatch.setattr(bff, "cloud_login", lambda: login)
    monkeypatch.setattr(cf.CloudLogin, "client", lambda self: fake)
    app = FastAPI()
    app.include_router(bff.router)
    app.dependency_overrides[require_desktop] = lambda: None
    return TestClient(app, raise_server_exceptions=False)


# -- C11 / SEC-MINOR-R3-1 -------------------------------------------------------


@pytest.mark.parametrize("code", [None, "conflict", "session_running", "other_409"])
def test_c11_uncoded_and_coded_409_patch_compute_mode_mapping(code: str | None) -> None:
    got = cloud_refusal_mapping(code, status=409, operation="patch_compute_mode")
    control = cloud_refusal_mapping("session_running", status=409, operation="patch_compute_mode")
    assert got == control
    assert got == CloudRefusalMapping(
        "compute.next_wake", None, silent=True, compute_next_wake_hint=True
    )
    assert got.refusal_key == "compute.next_wake"
    assert got.silent is True
    assert got.compute_next_wake_hint is True
    assert got.remedy_key is None


def test_c11_non_patch_compute_mode_409_behavior_unchanged() -> None:
    for op in ("steer", "create", None):
        m = cloud_refusal_mapping("session_running", status=409, operation=op)
        assert m.refusal_key == "refusal.session_running"
        assert m.silent is True
        assert m.compute_next_wake_hint is False

    for op in ("steer", "create"):
        uncoded = cloud_refusal_mapping("conflict", status=409, operation=op)
        assert uncoded.refusal_key == "refusal.generic"
        assert uncoded.refusal_key != "compute.next_wake"
    none_uncoded = cloud_refusal_mapping(None, status=409, operation=None)
    assert none_uncoded.refusal_key == "refusal.generic"


@pytest.mark.parametrize(
    "upstream",
    [
        httpx.Response(409, json={}),
        httpx.Response(409, json={"error": {"message": "raw upstream prose"}}),
        httpx.Response(409, json={"code": "some_unmapped_conflict"}),
        httpx.Response(409, text="conflict"),
        httpx.Response(409, content=b"upstream conflict"),
        httpx.Response(409, json={"code": "session_running"}),
    ],
)
def test_c11_bff_patch_compute_mode_409_returns_typed_409_no_store(
    monkeypatch: pytest.MonkeyPatch, upstream: httpx.Response
) -> None:
    exc = cc._cloud_failed(upstream)
    with _bff_client(monkeypatch, exc) as tc:
        res = tc.patch(
            "/v1/desktop/cloud-sessions/cloud:cs-1",
            json={"compute_mode": "fast"},
        )
    assert res.status_code == 409, (res.status_code, res.text)
    assert res.headers["content-type"].startswith("application/json")
    assert "no-store" in res.headers.get("cache-control", "")
    err = res.json()["error"]
    assert err["refusal_key"].endswith("compute.next_wake")
    assert err["refusal_key"] == "ui.chat.cloud_session.compute.next_wake"
    assert err["silent"] is True
    assert err["message"] == "Compute speed on next wake"
    for leak in ("KeyError", "Traceback", "Internal Server Error", "raw upstream prose"):
        assert leak not in res.text


def test_c11_bff_title_only_patch_uncoded_409_never_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exc = cc._cloud_failed(httpx.Response(409, json={}))
    with _bff_client(monkeypatch, exc) as tc:
        res = tc.patch(
            "/v1/desktop/cloud-sessions/cloud:cs-1",
            json={"title": "Renamed"},
        )
    assert res.status_code == 409
    assert "no-store" in res.headers.get("cache-control", "")
    assert res.json()["error"]["refusal_key"].endswith("refusal.generic")


def test_c11_bff_non_patch_409_steer_session_running_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exc = cc._cloud_failed(httpx.Response(409, json={"code": "session_running"}))
    fake = _PatchFakeClient(exc)
    login = cf.CloudLogin(1, "fixture", "generation", "https://api.radienthq.com")
    monkeypatch.setattr(bff, "cloud_login", lambda: login)
    monkeypatch.setattr(cf.CloudLogin, "client", lambda self: fake)
    app = FastAPI()
    app.include_router(bff.router)
    app.dependency_overrides[require_desktop] = lambda: None
    with TestClient(app, raise_server_exceptions=False) as tc:
        res = tc.post(
            "/v1/desktop/cloud-sessions/cloud:cs-1/steer",
            json={"text": "hello"},
        )
    # Steer with session_running must never surface the compute-speed settings key.
    assert res.status_code == 409, (res.status_code, res.text)
    assert "no-store" in res.headers.get("cache-control", "")
    err = res.json()["error"]
    assert err["refusal_key"] == "ui.chat.cloud_session.refusal.session_running"
    assert err["silent"] is True


# -- C12: shell CLI sign-in copy ------------------------------------------------


class _SteerFakeClient:
    fail_with: ClassVar[BaseException | None] = None
    bare_seen: ClassVar[list[str]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def steer(self, bare: str, text: str, **kw: Any) -> dict[str, Any]:
        type(self).bare_seen.append(bare)
        exc = type(self).fail_with
        assert isinstance(exc, BaseException)
        raise exc

    async def list_sessions(self, **kw: Any) -> Any:
        exc = type(self).fail_with
        assert isinstance(exc, BaseException)
        raise exc

    async def aclose(self) -> None:
        return None


def _auth_exceptions() -> list[BaseException]:
    return [
        LoginRequired("The Radient login was refused (HTTP 401)"),
        cc._cloud_failed(httpx.Response(401, json={"code": "unauthorized"})),
        cc._cloud_failed(httpx.Response(401, text="unauthorized")),
        RemoteComputeError("HTTP 401", code="unauthorized", status=401),
    ]


@pytest.fixture
def _capture_gc_diagnostics(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # A previous server test can leave both a live GC callback and a queue
    # writing into a deleted test directory. cli.main() points root logging
    # at the command's stderr. Keep these worker diagnostics in pytest's log
    # instead, without filtering the command output or stopping collections.
    logger = logging.getLogger("local_operator.gc_policy")
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "propagate", False)


@pytest.mark.usefixtures("_capture_gc_diagnostics")
@pytest.mark.parametrize("session_id", ["cs-abc", "cloud:cs-abc"])
@pytest.mark.parametrize("exc_index", [0, 1, 2, 3])
def test_c12_cli_main_resume_401_prints_cli_login_copy(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    session_id: str,
    exc_index: int,
) -> None:
    monkeypatch.setattr(cc, "has_radient_login", lambda: True)
    monkeypatch.setattr(cc, "CloudComputeClient", _SteerFakeClient)
    _SteerFakeClient.bare_seen = []
    exc = _auth_exceptions()[exc_index]
    _SteerFakeClient.fail_with = exc

    monkeypatch.setattr(sys, "argv", ["lop", "cloud", "resume", session_id, "hi"])
    rc = cli.main()
    cap = capsys.readouterr()

    assert rc == 1
    assert cap.out == ""
    assert cap.err == CLI_SIGN_IN_COPY + "\n"
    assert "/login" not in cap.err
    assert "Run /login" not in cap.err
    assert "/login to sign in" not in cap.err
    assert "lop login radient" in cap.err
    assert "Traceback" not in cap.err
    assert _SteerFakeClient.bare_seen == ["cs-abc"]


def _run_cli_subprocess(
    boot: Path, argv: list[str], wt: str, tmp_path: Path
) -> subprocess.CompletedProcess[str]:
    home = tmp_path / "home"
    cfg = tmp_path / "cfg"
    (home / ".local-operator").mkdir(parents=True, exist_ok=True)
    cfg.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": wt,
            "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": str(home),
            "LOCAL_OPERATOR_CONFIG_DIR": str(cfg),
            "NO_PROXY": "*",
            "NO_COLOR": "1",
            "TERM": "dumb",
        }
    )
    for key in ("RICH_FORCE_TERMINAL", "FORCE_COLOR", "CLICOLOR_FORCE"):
        env.pop(key, None)
    proc = subprocess.Popen(
        [sys.executable, "-B", str(boot), *argv],
        cwd=wt,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate(timeout=10)
        raise AssertionError(f"CLI subprocess timed out for {argv}")
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


@pytest.mark.parametrize("session_id", ["cs-abc", "cloud:cs-abc"])
@pytest.mark.parametrize("mode", ["login_required", "cloud_401"])
def test_c12_real_subprocess_cli_main_resume_401(
    tmp_path: Path, session_id: str, mode: str
) -> None:
    wt = str(Path(__file__).resolve().parents[3])
    assert (Path(wt) / "local_operator" / "__init__.py").is_file()
    exc_expr = (
        'LoginRequired("refused 401")'
        if mode == "login_required"
        else "cc._cloud_failed(httpx.Response(401, json={'code': 'unauthorized'}))"
    )
    boot = tmp_path / f"boot_{mode}_{session_id.replace(':', '_')}.py"
    boot.write_text(
        "import sys, httpx, local_operator\n"
        f"assert local_operator.__file__.startswith({wt!r}), local_operator.__file__\n"
        "from local_operator.tunnels.errors import LoginRequired\n"
        "from local_operator.remote_compute import cloud_client as cc\n"
        f"_EXC = {exc_expr}\n"
        "class _C:\n"
        "    def __init__(self, *a, **k): pass\n"
        "    async def aclose(self): pass\n"
        "    async def steer(self, *a, **k): raise _EXC\n"
        "cc.CloudComputeClient = _C\n"
        "cc.has_radient_login = lambda: True\n"
        "from local_operator.cli import main\n"
        "sys.exit(main())\n"
    )
    res = _run_cli_subprocess(boot, ["cloud", "resume", session_id, "hi"], wt, tmp_path)
    assert res.returncode == 1, (res.returncode, res.stdout, res.stderr)
    assert res.stdout == ""
    assert res.stderr.strip() == CLI_SIGN_IN_COPY
    assert "/login" not in res.stderr
    assert "Traceback" not in res.stderr


@pytest.mark.usefixtures("_capture_gc_diagnostics")
@pytest.mark.parametrize(
    ("response", "needle"),
    [
        (httpx.Response(402, json={"code": "insufficient_credits"}), "Add credits"),
        (
            httpx.Response(403, json={"code": "preview_not_enabled"}),
            "Radient Cloud is not available for your account yet.",
        ),
    ],
)
def test_c12_cli_main_resume_402_and_403_copy_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    response: httpx.Response,
    needle: str,
) -> None:
    monkeypatch.setattr(cc, "has_radient_login", lambda: True)
    monkeypatch.setattr(cc, "CloudComputeClient", _SteerFakeClient)
    _SteerFakeClient.fail_with = cc._cloud_failed(response)
    monkeypatch.setattr(sys, "argv", ["lop", "cloud", "resume", "cs-abc", "hi"])

    rc = cli.main()
    cap = capsys.readouterr()
    assert rc == 1
    assert cap.out == ""
    assert needle in cap.err
    assert "Traceback" not in cap.err
    assert "lop login radient" not in cap.err
    if response.status_code == 402:
        assert cap.err.count("Add credits") == 1


@pytest.mark.usefixtures("_capture_gc_diagnostics")
@pytest.mark.parametrize("exc_index", [0, 1])
def test_c12_sessions_cloud_401_stderr_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exc_index: int,
) -> None:
    monkeypatch.setattr(cc, "has_radient_login", lambda: True)
    monkeypatch.setattr(cc, "CloudComputeClient", _SteerFakeClient)
    _SteerFakeClient.fail_with = _auth_exceptions()[exc_index]
    monkeypatch.setattr(sys, "argv", ["lop", "sessions", "--cloud"])

    rc = cli.main()
    cap = capsys.readouterr()
    assert rc == 1
    assert cap.out == ""
    assert cap.err == SESSIONS_LIST_SIGN_IN_COPY + "\n"
    assert "Traceback" not in cap.err


@pytest.mark.usefixtures("_capture_gc_diagnostics")
def test_c12_gc_is_captured_but_unrelated_cli_warnings_still_reach_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def refuse(self: Any, **kw: Any) -> None:
        logging.getLogger("local_operator.gc_policy").warning("worker diagnostic")
        logging.getLogger(__name__).warning("command diagnostic")
        raise LoginRequired("not signed in")

    monkeypatch.setattr(cc, "has_radient_login", lambda: True)
    monkeypatch.setattr(cc, "CloudComputeClient", _SteerFakeClient)
    monkeypatch.setattr(_SteerFakeClient, "list_sessions", refuse)
    monkeypatch.setattr(sys, "argv", ["lop", "sessions", "--cloud"])
    rc = cli.main()
    cap = capsys.readouterr()
    assert rc == 1 and cap.out == ""
    assert "worker diagnostic" in caplog.messages and "worker diagnostic" not in cap.err
    assert "command diagnostic" in cap.err and cap.err.endswith(SESSIONS_LIST_SIGN_IN_COPY + "\n")


def test_c13_cloud_resume_empty_bare_id_names_input_problem(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cc, "has_radient_login", lambda: True)
    rc = cli.cloud_command(
        argparse.Namespace(cloud_command="resume", session_id="cloud:", prompt="hi", json=False)
    )
    cap = capsys.readouterr()
    assert rc == 1
    assert cap.out == ""
    assert "Enter a cloud session ID after cloud:" in cap.err
    assert "lop cloud resume cloud:<session_id>" in cap.err
    assert "start your session" not in cap.err
    assert "Traceback" not in cap.err


# -- SEC-NIT-R3-2: IPv6 bracket normalization ----------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://[::1]", "http://[::1]"),
        ("http://[::1]/", "http://[::1]"),
        ("http://[::1]:8080", "http://[::1]:8080"),
        ("http://[0:0:0:0:0:0:0:1]:9000", "http://[0:0:0:0:0:0:0:1]:9000"),
        ("http://[::ffff:127.0.0.1]:9000", "http://[::ffff:127.0.0.1]:9000"),
        ("http://[::ffff:127.0.0.1]", "http://[::ffff:127.0.0.1]"),
        ("http://127.0.0.1:8080", "http://127.0.0.1:8080"),
        ("http://127.0.0.1", "http://127.0.0.1"),
        ("http://localhost:8080", "http://localhost:8080"),
        ("https://api.radienthq.com", "https://api.radienthq.com"),
        ("https://api.radienthq.com:443", "https://api.radienthq.com"),
        ("https://api.radienthq.com:8443", "https://api.radienthq.com:8443"),
    ],
)
def test_sec_nit_r3_2_validate_base_url_ipv6_and_loopback_roundtrip(
    raw: str, expected: str
) -> None:
    got = validate_cloud_server_base_url(raw)
    assert got == expected
    # Round-trip: normalized value must re-validate to itself with a valid port.
    assert validate_cloud_server_base_url(got) == expected
    parsed = urllib.parse.urlsplit(got)
    _ = parsed.port  # raises ValueError if netloc is malformed
    assert parsed.hostname is not None
    assert parsed.hostname == urllib.parse.urlsplit(expected).hostname

    async def _exercise() -> None:
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json={}))
        async with httpx.AsyncClient(transport=transport) as hc:
            client = RunnerControlClient(
                cloud_server_base_url=got, run_token="tok_test_token", client=hc
            )
            assert client.origin == expected
            assert client.runners_base == f"{expected}/v1/remote-compute/runners"
            assert validate_cloud_server_base_url(client.origin) == expected
            await client.aclose()

    asyncio.run(_exercise())


@pytest.mark.parametrize(
    "bad",
    [
        "http://127.evil.com",
        "http://0x7f000001",
        "http://127.1",
        "http://2130706433",
        "http://[::2]",
        "http://::1",
        "http://[::1]:99999",
    ],
)
def test_sec_nit_r3_2_non_loopback_or_malformed_still_refused(bad: str) -> None:
    with pytest.raises(RunnerBootError):
        validate_cloud_server_base_url(bad)


# -- CI Linux shard fix: /proc/self/environ read before PR_SET_DUMPABLE=0 --------


def _run_fd_scrub_unit(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    proc_result: bytes | OSError,
) -> tuple[int, dict[str, Any], list[str]]:
    events: list[str] = []
    token = "unit-fd-scrub-token-0123456789abcdef"
    orig_exists = Path.exists
    orig_read_bytes = Path.read_bytes

    def _fake_exists(self: Path) -> bool:
        if str(self) == "/proc/self/environ":
            return True
        return orig_exists(self)

    def _fake_read_bytes(self: Path) -> bytes:
        if str(self) == "/proc/self/environ":
            events.append("read_proc")
            if isinstance(proc_result, BaseException):
                raise proc_result
            return proc_result
        return orig_read_bytes(self)

    def _fake_load(*, allow_reexec: bool = True) -> tuple[str, bool]:
        assert allow_reexec is True
        events.append("load_token")
        return token, False

    def _fake_prctl() -> dict[str, int]:
        events.append("prctl")
        return {"prctl_4": 0, "prctl_38": 1}

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(Path, "exists", _fake_exists)
    monkeypatch.setattr(Path, "read_bytes", _fake_read_bytes)
    monkeypatch.setattr(runner_mod, "load_initial_run_token", _fake_load)
    monkeypatch.setattr(runner_mod, "apply_prctl_hardening", _fake_prctl)
    monkeypatch.delenv("LOP_RUN_TOKEN", raising=False)
    monkeypatch.delenv("RADIENT_API_KEY", raising=False)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    rc = runner_mod._self_test_fd_scrub_child()
    out = capsys.readouterr()
    report = json.loads(out.out.strip().splitlines()[-1])
    return rc, report, events


@pytest.mark.parametrize(
    "err",
    [
        PermissionError(13, "Permission denied"),
        OSError(5, "Input/output error"),
    ],
)
def test_fd_scrub_child_linux_proc_environ_permission_denied_does_not_fail(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    err: OSError,
) -> None:
    """After PR_SET_DUMPABLE=0 Linux chowns /proc/self/environ to root 0400;
    even a residual EACCES before prctl must never turn a clean env into exit 1.
    """
    rc, report, events = _run_fd_scrub_unit(monkeypatch, capsys, err)
    assert events == ["load_token", "read_proc", "prctl"]
    assert rc == 0
    assert report["ok"] is True
    assert report["env_clean"] is True
    assert report["proc_self_environ_clean"] is None
    assert report["prctl_applied"] is True


def test_fd_scrub_child_linux_reads_proc_environ_before_prctl(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, report, events = _run_fd_scrub_unit(monkeypatch, capsys, b"PATH=/usr/bin\0HOME=/tmp\0")
    assert events == ["load_token", "read_proc", "prctl"]
    assert rc == 0
    assert report["ok"] is True
    assert report["proc_self_environ_clean"] is True


def test_fd_scrub_child_linux_proc_environ_leak_still_fails_closed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    token = "unit-fd-scrub-token-0123456789abcdef"
    leaky = b"PATH=/usr/bin\0LOP_RUN_TOKEN=" + token.encode("utf-8") + b"\0"
    rc, report, events = _run_fd_scrub_unit(monkeypatch, capsys, leaky)
    assert events == ["load_token", "read_proc", "prctl"]
    assert rc == 1
    assert report["ok"] is False
    assert report["proc_self_environ_clean"] is False
