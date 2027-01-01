from __future__ import annotations

from typing import Any, cast

"""Unit & loopback integration tests for Radient Cloud runner supervisor (P4, RFC §3.2)."""


import asyncio
import hashlib
import io
import json
import logging
import os
import stat
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import yaml

from local_operator.agent_shell import DAEMON_BEARER_ENVS, without_daemon_bearer
from local_operator.remote_compute import runner as runner_mod
from local_operator.remote_compute.runner import (
    PR_GET_DUMPABLE,
    PR_GET_NO_NEW_PRIVS,
    PR_SET_DUMPABLE,
    PR_SET_NO_NEW_PRIVS,
    CloudRunnerSupervisor,
    IsolationProbeError,
    RunnerBootError,
    RunnerControlClient,
    UnsafeSnapshotError,
    _probe_task_role_zero_permissions,
    build_reexec_env,
    build_runner_config_values,
    load_initial_run_token,
    read_prctl_int,
    run_image_probes_strict,
    run_isolation_probes,
    safe_extract_archive,
    validate_cloud_server_base_url,
    write_runner_config,
)
from local_operator.tools.shell_env import ShellEnvironmentPolicy, child_environment
from local_operator.tunnels.errors import RequestFailed
from local_operator.tunnels.gateway import MAX_STREAM_SECONDS, Gateway
from local_operator.tunnels.relay.connector import PROTOCOL, RELAY_URL, RelayGrant

# -- Fixtures ---------------------------------------------------------------


def _mock_shared() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"ok": True}))
    )


def _rsa_jwk_and_key():
    from cryptography.hazmat.primitives.asymmetric import rsa
    from jwt.algorithms import RSAAlgorithm

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
    pub["kid"] = "test-kid-1"
    pub["alg"] = "RS256"
    return pub, key


def _connection(gateway_port: int = 4100, mobile_port: int = 4098) -> dict[str, Any]:
    from local_operator.tunnels.config import ORIGIN_ISSUER

    pub, _ = _rsa_jwk_and_key()
    tid = "tun-" + uuid.uuid4().hex[:12]
    host = f"{uuid.uuid4().hex}-lop.radienthq.com"
    return {
        "origin_auth": {
            "issuer": ORIGIN_ISSUER,
            "jwks": {"keys": [pub]},
            "owner_account_id": "acct-test",
            "tunnel_id": tid,
            "version": 7,
        },
        "gateway_port": gateway_port,
        "tunnel": {
            "id": tid,
            "version": 7,
            "gateway_port": gateway_port,
            "hostname": f"{tid}.radienthq.com",
            "harnesses": [
                {"id": "local-operator", "enabled": True, "port": mobile_port, "hostname": host}
            ],
        },
    }


def _relay_block() -> dict[str, Any]:
    import datetime as dt

    exp = (
        (dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=10))
        .isoformat()
        .replace("+00:00", "Z")
    )
    return {
        "url": RELAY_URL,
        "token": "relay-token-" + uuid.uuid4().hex,
        "expires_at": exp,
        "protocol": PROTOCOL,
    }


# -- prctl & step-1 fd / env hygiene -----------------------------------------


def test_prctl_constants_match_linux_uapi():
    # Linux UAPI: PR_SET_NO_NEW_PRIVS = 38, PR_GET_NO_NEW_PRIVS = 39 (never 123).
    assert PR_SET_DUMPABLE == 4
    assert PR_GET_DUMPABLE == 3
    assert PR_SET_NO_NEW_PRIVS == 38
    assert PR_GET_NO_NEW_PRIVS == 39


@pytest.fixture
def _isolated_boot_hardening(monkeypatch: pytest.MonkeyPatch):
    # The real runner owns its process; these boots share a pytest worker.
    # Non-dumpable workers disappear from lsof's cwd table, and no_new_privs
    # cannot be undone. Exercise the real syscalls in a disposable child.
    flags = (PR_GET_DUMPABLE, PR_GET_NO_NEW_PRIVS)
    before = tuple(read_prctl_int(flag) for flag in flags)
    harden = Mock(wraps=_harden_child)
    monkeypatch.setattr(runner_mod, "apply_prctl_hardening", harden)
    yield
    harden.assert_called_once_with()
    assert tuple(read_prctl_int(flag) for flag in flags) == before


def test_prctl_hardening_child_subprocess():
    _harden_child()


def _harden_child() -> None:
    """Run real prctl syscalls in a child so parent pytest process is untouched."""
    code = (
        "import json; from local_operator.remote_compute.runner "
        "import apply_prctl_hardening, read_prctl_int, "
        "PR_GET_NO_NEW_PRIVS, PR_GET_DUMPABLE; apply_prctl_hardening(); "
        "print(json.dumps({'nnp': read_prctl_int(PR_GET_NO_NEW_PRIVS), "
        "'dump': read_prctl_int(PR_GET_DUMPABLE)}))"
    )
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(Path.cwd())}
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=30
    )
    assert out.returncode == 0, out.stderr
    data = json.loads(out.stdout.strip().splitlines()[-1])
    if sys.platform.startswith("linux"):
        assert data == {"nnp": 1, "dump": 0}
    else:
        # macOS has no Linux prctl; helper is a clean no-op (None values).
        assert data == {"nnp": None, "dump": None}


@pytest.mark.parametrize(
    "bad_name",
    [
        "LOP_RUN_TOKEN",
        "RADIENT_API_KEY",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONSTARTUP",
        "PYTHONINSPECT",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "BASH_ENV",
        "DATA_GYM_CACHE_DIR",
        "TIKTOKEN_CACHE_DIR",
        "LOCAL_OPERATOR_PATH_PRIMED",
    ],
)
def test_build_reexec_env_strips_every_python_and_token_hook(bad_name: str):
    base = {
        "PATH": "/opt/lop/bin:/usr/bin",
        "HOME": "/workspace/home",
        bad_name: "/evil/path-or-value",
        "PYTHONPATH": "/evil/pp",
        "LOP_RUN_TOKEN": "tok-secret-value",
        "RADIENT_API_KEY": "tok-secret-value",
        "LOP_CLOUD_SERVER_BASE_URL": "https://api.radienthq.com",
    }
    clean = build_reexec_env(base, token_fd=9)
    assert bad_name not in clean, f"{bad_name} leaked into re-exec env"
    assert "LOP_RUN_TOKEN" not in clean
    assert "RADIENT_API_KEY" not in clean
    assert "PYTHONPATH" not in clean and "PYTHONHOME" not in clean and "PYTHONSTARTUP" not in clean
    assert clean["HOME"] == "/workspace/home"
    assert clean["LOP_RUNNER_REEXECED"] == "1"
    assert clean["LOP_RUN_TOKEN_FD"] == "9"


_IMAGE_PATH = "/opt/lop/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/sbin:/usr/bin:/bin"
_IMAGE_HINTS = {"LOCAL_OPERATOR_PATH_PRIMED": "1", "TIKTOKEN_CACHE_DIR": "/opt/tiktoken-cache"}


def test_baked_startup_hints_reach_runtime_but_not_tools(monkeypatch):
    from local_operator.session.runtime.launch import _runtime_env

    monkeypatch.setattr(runner_mod, "_has_baked_tokenizer", lambda: True)
    clean = build_reexec_env({"PATH": _IMAGE_PATH, **_IMAGE_HINTS}, token_fd=7)
    unprimed = build_reexec_env({"PATH": _IMAGE_PATH}, token_fd=7)
    assert not unprimed.keys() & _IMAGE_HINTS.keys()
    assert clean == {**unprimed, **_IMAGE_HINTS}
    assert clean["PATH"] == _IMAGE_PATH
    clean.pop("LOP_RUN_TOKEN_FD")  # consumed by load_initial_run_token before session startup
    monkeypatch.setattr(os, "environ", clean)
    runtime = _runtime_env("abcdef123456", "/workspace", defer_materialise=False)
    assert _IMAGE_HINTS.items() <= runtime.items()
    policy = ShellEnvironmentPolicy(mode="allowlist", inherit=(), exclude=frozenset())
    assert not _IMAGE_HINTS.keys() & child_environment(policy, parent=runtime).keys()


@pytest.mark.parametrize("value", ["", "0", "true", "1 ", "1\n"])
def test_non_image_marker_does_not_prime_path(value):
    clean = build_reexec_env({"PATH": _IMAGE_PATH, "LOCAL_OPERATOR_PATH_PRIMED": value}, token_fd=7)
    assert "LOCAL_OPERATOR_PATH_PRIMED" not in clean


def test_non_image_path_does_not_gain_trusted_marker():
    clean = build_reexec_env(
        {
            "PATH": "/opt/lop/bin:/usr/local/bin:/workspace/bin:/usr/bin:/bin",
            "LOCAL_OPERATOR_PATH_PRIMED": "1",
        },
        token_fd=7,
    )
    assert "LOCAL_OPERATOR_PATH_PRIMED" not in clean


def test_cache_override_never_consulted_even_with_a_baked_seed(monkeypatch):
    def unexpected():
        pytest.fail("only the exact Dockerfile constant can select the image cache")

    monkeypatch.setattr(runner_mod, "_has_baked_tokenizer", unexpected)
    for cache in ("", "/opt/tiktoken-cache/", "/opt/tiktoken-cache/../other", "/workspace/cache"):
        clean = build_reexec_env({"TIKTOKEN_CACHE_DIR": cache}, token_fd=7)
        assert "TIKTOKEN_CACHE_DIR" not in clean


@pytest.mark.parametrize(
    "fault", [None, "missing", "symlink", "linked-dir", "owner", "writable", "unreadable"]
)
def test_only_readable_immutable_image_seed_survives(monkeypatch, fault):
    # Model the image filesystem without creating /opt or needing root on a test host.
    cache = Path("/opt/tiktoken-cache")
    url = b"https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
    seed = cache / hashlib.sha1(url, usedforsecurity=False).hexdigest()

    def lstat(path):
        assert path in (cache.parent, cache, seed)
        if fault == "missing" and path == seed:
            raise FileNotFoundError
        mode = stat.S_IFREG if path == seed else stat.S_IFDIR
        if (fault == "symlink" and path == seed) or (fault == "linked-dir" and path == cache):
            mode = stat.S_IFLNK
        return SimpleNamespace(st_mode=mode, st_uid=10001 if fault == "owner" else 0)

    def access(path, mode):
        if mode == os.W_OK:
            return fault == "writable" and path == cache
        assert mode == os.R_OK and path == seed
        return fault != "unreadable"

    image_os = SimpleNamespace(lstat=lstat, access=access, R_OK=os.R_OK, W_OK=os.W_OK)
    monkeypatch.setattr(runner_mod, "os", image_os)
    clean = build_reexec_env(_IMAGE_HINTS, token_fd=7)
    assert ("TIKTOKEN_CACHE_DIR" in clean) is (fault is None)
    assert clean["LOCAL_OPERATOR_PATH_PRIMED"] == "1"


def test_real_execve_reexec_never_executes_pythonpath_sitecustomize(tmp_path: Path):
    """Counterfactual: poison PYTHONPATH at runtime after boot, before execve.

    Boot 1 env has NO PYTHONPATH (clean exec), script sets PYTHONPATH to a dir
    containing malicious sitecustomize.py then calls exec_token_reexec.
    If re-exec leaked PYTHONPATH, boot 2 would run sitecustomize.py and write
    `marker` before scrubbing the token.
    """
    poison_dir = tmp_path / "poison"
    poison_dir.mkdir()
    marker = tmp_path / "sitecustomize-ran.txt"
    (poison_dir / "sitecustomize.py").write_text(
        f"import pathlib; pathlib.Path({str(marker)!r}).write_text('PWNED')\n", encoding="utf-8"
    )
    token = "run-token-super-secret-0123456789abcdef"

    clean_env = {
        "PATH": _IMAGE_PATH,
        **_IMAGE_HINTS,
        "HOME": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    # stdin and -m both import this checkout via cwd without a PYTHONPATH. A
    # driver file under tmp_path instead selects the venv's editable checkout.
    driver = (
        "import os, sys\n"
        "from local_operator.remote_compute.runner import exec_token_reexec\n"
        f"os.environ['PYTHONPATH'] = {str(poison_dir)!r}\n"
        f"os.environ['PYTHONINSPECT'] = '1'\n"
        f"os.environ['LOP_RUN_TOKEN'] = {token!r}\n"
        f"exec_token_reexec({token!r}, argv=[sys.executable, "
        "'-m', 'local_operator.remote_compute.runner', "
        "'--self-test-fd-scrub'])\n"
    )
    proc = subprocess.run(
        [sys.executable, "-"],
        input=driver,
        cwd=Path(__file__).resolve().parents[3],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert not marker.exists(), "sitecustomize.py executed after re-exec — PYTHONPATH leaked!"
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["ok"] is True
    assert report["reexec_marker"] is True
    assert report["env_clean"] is True


def test_load_initial_run_token_pops_env_token_and_fd(tmp_path: Path):
    r, w = os.pipe()
    token = "fd-run-token-abcdef0123456789"
    os.write(w, token.encode())
    os.close(w)
    try:
        tok, needs_sup = load_initial_run_token(token_fd=r, allow_reexec=False)
        assert tok == token
        assert needs_sup is False
    finally:
        try:
            os.close(r)
        except OSError:
            pass


# -- Server base URL validation --------------------------------------------


def test_validate_cloud_server_base_url_rules():
    assert (
        validate_cloud_server_base_url("https://api.radienthq.com") == "https://api.radienthq.com"
    )
    assert (
        validate_cloud_server_base_url("https://api.radienthq.com/") == "https://api.radienthq.com"
    )
    assert (
        validate_cloud_server_base_url("https://rc-abc123.radienthq.com")
        == "https://rc-abc123.radienthq.com"
    )
    assert validate_cloud_server_base_url("http://127.0.0.1:8791") == "http://127.0.0.1:8791"
    for bad in (
        "http://api.radienthq.com",
        "https://evil.radienthq.com",
        "https://api.radienthq.com.evil.com",
        "https://api.radienthq.com.",
        "https://user:pw@api.radienthq.com",
        "https://api.radienthq.com/v1",
        "https://api.radienthq.com?x=1",
        "https://api.radienthq.com#frag",
    ):
        with pytest.raises(ValueError):
            validate_cloud_server_base_url(bad)


# -- Nested config.yml & 6-var shell allowlist -------------------------------


def test_runner_config_nested_values_and_0600(tmp_path: Path):
    p = write_runner_config(tmp_path / "cfg", "https://api.radienthq.com")
    doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert isinstance(doc, dict) and set(doc.keys()) == {"values"}
    vals = doc["values"]
    assert vals["radient_base_url"] == "https://api.radienthq.com/v1"
    assert vals["shell_environment"] == {"mode": "allowlist", "inherit": [], "exclude": []}
    assert vals["classification"] == {"auto": False}
    assert "radient_base_url" not in doc  # flat root key would be dropped by config manager
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    inner = build_runner_config_values("https://rc-test.radienthq.com")
    assert inner["radient_base_url"] == "https://rc-test.radienthq.com/v1"


def test_shell_allowlist_six_base_vars_and_without_daemon_bearer_pin():
    parent = {
        "HOME": "/workspace/home",
        "LOGNAME": "lop",
        "PATH": "/usr/bin:/bin",
        "SHELL": "/bin/sh",
        "TERM": "xterm-256color",
        "USER": "lop",
        "RADIENT_API_KEY": "secret-run-token",
        "RADIENT_API_BASE_URL": "https://api.radienthq.com/v1",
        "LOP_RUN_TOKEN": "secret-run-token",
        "GH_TOKEN": "ghp_secret",
    }
    pol = ShellEnvironmentPolicy(mode="allowlist", inherit=(), exclude=frozenset())
    out = child_environment(pol, parent=parent)
    assert set(out.keys()) <= {"HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER"}
    assert "RADIENT_API_KEY" not in out
    assert "RADIENT_API_BASE_URL" not in out
    assert "LOP_RUN_TOKEN" not in out

    # Pin: daemon's session child env filter strips ONLY desktop bearer, never model auth.
    assert DAEMON_BEARER_ENVS == ("LOCAL_OPERATOR_DESKTOP_TOKEN",)
    sess_env = dict(parent, LOCAL_OPERATOR_DESKTOP_TOKEN="desktop-bearer")
    cleaned = without_daemon_bearer(sess_env)
    assert "LOCAL_OPERATOR_DESKTOP_TOKEN" not in cleaned
    assert cleaned["RADIENT_API_KEY"] == "secret-run-token"
    assert cleaned["RADIENT_API_BASE_URL"] == "https://api.radienthq.com/v1"


def test_probe_spawn_env_stripping_preserves_session_environ(monkeypatch):
    from local_operator import memory_guard
    from local_operator.proc_env import strip_run_credentials

    monkeypatch.setattr(
        os,
        "environ",
        {"PATH": "/usr/bin", "RADIENT_API_KEY": "run-key", "LOP_RUN_TOKEN": "run-tok"},
    )
    captured = {}

    def fake_run(argv, **kwargs):
        captured["env"] = kwargs.get("env")

        class R:
            returncode = 0
            stdout = ""

        return R()

    monkeypatch.setattr("subprocess.run", fake_run)
    memory_guard._run_probe(["/usr/bin/true"], 1.0)
    assert "RADIENT_API_KEY" not in captured["env"]
    assert "LOP_RUN_TOKEN" not in captured["env"]
    # Session-runtime process env itself is NEVER mutated by spawn filters.
    assert os.environ["RADIENT_API_KEY"] == "run-key"
    assert os.environ["LOP_RUN_TOKEN"] == "run-tok"
    assert "RADIENT_API_KEY" not in strip_run_credentials({"RADIENT_API_KEY": "x"})


# -- Archive safety, token scan & workspace build ----------------------------


def _make_tar(path: Path, members: list[tuple[str, bytes, bytes]], *, kind: str = "normal") -> Path:
    raw = path.with_suffix(".tar")
    with tarfile.open(raw, "w", format=tarfile.PAX_FORMAT) as tf:
        for name, data, typeflag in members:
            info = tarfile.TarInfo(name)
            info.type = typeflag
            if typeflag == tarfile.REGTYPE:
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            else:
                info.linkname = data.decode() if data else ""
                tf.addfile(info)
    # gzip compress (supported by safe_extract_archive)
    import gzip

    out = path
    with gzip.open(out, "wb") as gz:
        gz.write(raw.read_bytes())
    return out


def test_safe_extract_rejects_traversal_absolute_symlink_hardlink_and_token(tmp_path: Path):
    tok = "super-secret-run-token-xyz"
    # 1. Path traversal
    p1 = _make_tar(tmp_path / "trav.tar.gz", [("../escape.txt", b"bad", tarfile.REGTYPE)])
    with pytest.raises(UnsafeSnapshotError):
        safe_extract_archive(p1, tmp_path / "out1", run_token=tok)
    assert not (tmp_path / "escape.txt").exists()

    # 2. Absolute path
    p2 = _make_tar(tmp_path / "abs.tar.gz", [("/abs-escape.txt", b"bad", tarfile.REGTYPE)])
    with pytest.raises(UnsafeSnapshotError):
        safe_extract_archive(p2, tmp_path / "out2", run_token=tok)

    # 3. Escaping symlink
    p3 = _make_tar(tmp_path / "sym.tar.gz", [("link", b"../../outside", tarfile.SYMTYPE)])
    with pytest.raises(UnsafeSnapshotError):
        safe_extract_archive(p3, tmp_path / "out3", run_token=tok)

    # 4. Escaping hardlink
    p4 = _make_tar(tmp_path / "hard.tar.gz", [("hl", b"../../outside", tarfile.LNKTYPE)])
    with pytest.raises(UnsafeSnapshotError):
        safe_extract_archive(p4, tmp_path / "out4", run_token=tok)

    # 5. Member containing run token bytes
    p5 = _make_tar(
        tmp_path / "leak.tar.gz", [("notes.txt", f"token={tok}".encode(), tarfile.REGTYPE)]
    )
    with pytest.raises(UnsafeSnapshotError):
        safe_extract_archive(p5, tmp_path / "out5", run_token=tok)


def test_build_workspace_archive_preserves_git_objects_excludes_caches_and_scans_token(
    tmp_path: Path,
):
    from local_operator.remote_compute.runner import build_workspace_archive

    ws = tmp_path / "ws"
    (ws / ".git" / "refs" / "heads").mkdir(parents=True)
    (ws / ".git" / "objects" / "ab").mkdir(parents=True)
    (ws / "node_modules" / "pkg").mkdir(parents=True)
    (ws / ".venv" / "bin").mkdir(parents=True)
    (ws / "__pycache__").mkdir(parents=True)
    (ws / ".git" / "refs" / "heads" / "main").write_bytes(b"deadbeef\n")
    (ws / ".git" / "objects" / "ab" / "cd").write_bytes(b"gitobject")
    (ws / "src.py").write_text("print('hi')\n")
    (ws / "node_modules" / "pkg" / "index.js").write_text("x=1")
    (ws / ".venv" / "bin" / "python").write_text("bin")

    scratch = tmp_path / "scratch"
    built = build_workspace_archive(ws, scratch)
    assert built.path.exists() and len(built.sha256) == 64
    dest = tmp_path / "restored"
    dest.mkdir()
    safe_extract_archive(built.path, dest)
    assert (dest / ".git" / "refs" / "heads" / "main").is_file()
    assert (dest / ".git" / "objects" / "ab" / "cd").is_file()
    assert (dest / "src.py").is_file()
    assert not (dest / "node_modules").exists()
    assert not (dest / ".venv").exists()
    assert not (dest / "__pycache__").exists()

    # Pre-upload token byte scan refuses archive creation.
    (ws / "leak.txt").write_text("bearer run-tok-123456")
    with pytest.raises(UnsafeSnapshotError):
        build_workspace_archive(ws, tmp_path / "scratch2", run_token="run-tok-123456")


# -- Image probes.py strict gate --------------------------------------------


def _fake_probe_script(
    tmp_path: Path,
    *,
    rc: int,
    failed: list[str],
    probe_count: int = 7,
    omit_required: bool = False,
) -> Path:
    script = tmp_path / f"probes-{uuid.uuid4().hex}.py"
    names = (
        ["4b_egress", "4c_egress2", "4d_proc", "4e_ptrace"]
        if omit_required
        else ["4a_creds_endpoint", "4f_no_ps", "4g_git_wrapper"]
    )
    names = names + [f"p{i}" for i in range(max(0, probe_count - len(names)))]
    script.write_text(
        "import argparse, json, os, sys\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--out', type=__import__('pathlib').Path)\n"
        "p.add_argument('--key-fd', type=int)\n"
        "p.add_argument('--key-prefix-chars', type=int, default=0)\n"
        "p.add_argument('--token-parameter-arn', default='')\n"
        "a = p.parse_args()\n"
        "assert 'LOP_RUN_TOKEN' not in os.environ and 'RADIENT_API_KEY' not in os.environ\n"
        "assert 'LOCAL_OPERATOR_PATH_PRIMED' not in os.environ\n"
        "assert 'TIKTOKEN_CACHE_DIR' not in os.environ\n"
        "fd_data = os.read(a.key_fd, 4096).decode()\n"
        "assert len(fd_data) > 10, 'fd carried no token'\n"
        f"probes = [{{'name': n, 'pass': True}} for n in {names!r}]\n"
        f"report = {{'probes': probes, 'failed': {json.dumps(failed)}}}\n"
        "a.out.write_text(json.dumps(report))\n"
        f"sys.exit({rc})\n",
        encoding="utf-8",
    )
    return script


def test_image_probes_strict_pass_and_env_isolation(tmp_path: Path, monkeypatch):
    script = _fake_probe_script(tmp_path, rc=0, failed=[])
    # Ambient LOP_CLOUD_PROBES_* env overrides are NOT honored (explicit kwargs only).
    monkeypatch.setenv("LOP_CLOUD_PROBES_SCRIPT", "/nonexistent/must-not-be-used.py")
    monkeypatch.setenv("LOP_CLOUD_PROBES_PYTHON", "/nonexistent/python")
    monkeypatch.setenv("LOP_RUN_TOKEN", "env-leak-should-not-happen")
    monkeypatch.setenv("RADIENT_API_KEY", "env-leak-should-not-happen")
    for name, value in _IMAGE_HINTS.items():
        monkeypatch.setenv(name, value)
    out = run_image_probes_strict(
        "run-token-1234567890",
        probes_python=sys.executable,
        probes_script=str(script),
        token_parameter_arn="arn:aws:ssm:ca-central-1:123456789012:parameter/radient/prod/probe",
        scratch_dir=tmp_path / "out",
    )
    assert out["image_probes_passed"] is True and out["probe_count"] == 7


@pytest.mark.parametrize(
    "rc,failed,omit",
    [
        (1, ["4f_no_ps"], False),
        (0, ["4g_git_wrapper"], False),
        (2, ["4b_egress"], False),
        (1, ["unknown"], False),
        (0, [], True),  # exit 0, empty failed[], but required probes missing -> refuse
    ],
)
def test_image_probes_strict_fails_closed_on_nonzero_or_failed_probes(
    tmp_path: Path, monkeypatch, rc, failed, omit
):
    script = _fake_probe_script(tmp_path, rc=rc, failed=failed, omit_required=omit)
    with pytest.raises(IsolationProbeError):
        run_image_probes_strict(
            "run-token-1234567890",
            probes_python=sys.executable,
            probes_script=str(script),
            scratch_dir=tmp_path,
        )


def test_image_probes_missing_on_linux_fails_closed(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(IsolationProbeError):
        run_image_probes_strict(
            "run-token-1234567890",
            probes_python=sys.executable,
            probes_script=str(tmp_path / "missing-probes.py"),
            scratch_dir=tmp_path,
        )


# -- Task IAM role zero-permission probe (P4 OBS1) -----------------------------


class _FakeAwsCall:
    def __init__(self, outcome: Any):
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class _FakeBotocoreSession:
    def __init__(self, s3_outcome: Any, ssm_outcome: Any, init_error: Exception | None = None):
        self.list_buckets = _FakeAwsCall(s3_outcome)
        self.get_parameter = _FakeAwsCall(ssm_outcome)
        self.init_error = init_error
        self.create_client_calls: list[tuple[str, dict[str, Any]]] = []
        self._clients = {
            "s3": SimpleNamespace(list_buckets=self.list_buckets),
            "ssm": SimpleNamespace(get_parameter=self.get_parameter),
        }

    def create_client(self, service_name: str, **kwargs: Any) -> Any:
        self.create_client_calls.append((service_name, kwargs))
        if self.init_error is not None:
            raise self.init_error
        return self._clients[service_name]


class _FakeBoto3Session:
    """boto3.Session double exposing `.client(name, config=...)` for fallback test."""

    def __init__(self, session: _FakeBotocoreSession):
        self._inner = session
        self.session_kwargs: dict[str, Any] | None = None
        self.client_calls: list[tuple[str, dict[str, Any]]] = []

    def client(self, service_name: str, **kwargs: Any) -> Any:
        self.client_calls.append((service_name, kwargs))
        return self._inner.create_client(service_name, **kwargs)


def _ecs_denied() -> Any:
    from botocore.exceptions import ClientError

    return ClientError({"Error": {"Code": "AccessDenied", "Message": "denied"}}, "Probe")


def _ecs_client_error(code: str) -> Any:
    from botocore.exceptions import ClientError

    return ClientError({"Error": {"Code": code, "Message": code}}, "Probe")


def _setup_ecs_creds(
    monkeypatch: pytest.MonkeyPatch,
    rel_uri: str = "/v2/credentials/test",
    payload: dict[str, Any] | None = None,
) -> Any:
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", rel_uri)
    monkeypatch.setenv("AWS_REGION", "ca-central-1")
    if payload is None:
        payload = {
            "AccessKeyId": "unit-test-access-key",
            "SecretAccessKey": "unit-test-secret-key",
            "Token": "session-token-example",
            "RoleArn": "arn:aws:iam::123456789012:role/radient-task-zero",
        }
    body = json.dumps(payload).encode("utf-8")

    opened_urls: list[str] = []

    class _Opener:
        def open(self, url: str, timeout: float = 0):
            opened_urls.append(url)
            return io.BytesIO(body)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a, **k: _Opener())
    return opened_urls


@pytest.mark.parametrize(
    "denied_code", ["AccessDenied", "AccessDeniedException", "UnauthorizedOperation", "403"]
)
def test_task_role_probe_botocore_denied_when_boto3_missing(
    monkeypatch: pytest.MonkeyPatch,
    denied_code: str,
    _no_probe_network,
):
    from botocore.exceptions import ClientError

    opened_urls = _setup_ecs_creds(monkeypatch)
    # Simulate pure wheel /opt/lop: botocore present, boto3 absent.
    monkeypatch.setitem(sys.modules, "boto3", cast(Any, None))
    fake_session = _FakeBotocoreSession(
        ClientError({"Error": {"Code": denied_code}}, "ListBuckets"),
        ClientError({"Error": {"Code": denied_code}}, "GetParameter"),
    )
    monkeypatch.setattr("botocore.session.get_session", lambda: fake_session)

    out = _probe_task_role_zero_permissions(run_token="run-token-1234567890")

    assert out == {"task_role_checked": True, "boto3_available": False, "region": "ca-central-1"}
    assert opened_urls == ["http://169.254.170.2/v2/credentials/test"]
    assert sys.modules["boto3"] is None
    assert [name for name, _ in fake_session.create_client_calls] == ["s3", "ssm"]
    for _, kw in fake_session.create_client_calls:
        assert kw["aws_access_key_id"] == "unit-test-access-key"
        assert kw["aws_session_token"] == "session-token-example"
        assert kw["region_name"] == "ca-central-1"
        cfg = kw["config"]
        assert cfg.connect_timeout == 3 and cfg.read_timeout == 3
        assert cfg.retries == {"max_attempts": 1} and cfg.proxies == {}
    assert fake_session.list_buckets.calls == [{}]
    assert fake_session.get_parameter.calls == [{"Name": "/radient/prod/run-token-probe"}]


def test_task_role_probe_botocore_session_class_mock_with_boto3_present(
    monkeypatch: pytest.MonkeyPatch,
    _no_probe_network,
):
    _setup_ecs_creds(monkeypatch)
    fake_session = _FakeBotocoreSession(_ecs_denied(), _ecs_denied())
    monkeypatch.setattr("botocore.session.Session", lambda *a, **k: fake_session)

    out = _probe_task_role_zero_permissions(run_token="run-token-1234567890")

    assert out["task_role_checked"] is True and out["boto3_available"] is True
    assert [name for name, _ in fake_session.create_client_calls] == ["s3", "ssm"]


def test_task_role_probe_boto3_fallback_when_botocore_session_absent(
    monkeypatch: pytest.MonkeyPatch,
    _no_probe_network,
):
    _setup_ecs_creds(monkeypatch)
    inner = _FakeBotocoreSession(_ecs_denied(), _ecs_denied())
    fake_boto3 = _FakeBoto3Session(inner)
    monkeypatch.setitem(sys.modules, "botocore.session", cast(Any, None))
    monkeypatch.setattr("boto3.Session", lambda **kw: fake_boto3)

    out = _probe_task_role_zero_permissions(run_token="run-token-1234567890")

    assert out == {"task_role_checked": True, "boto3_available": True, "region": "ca-central-1"}
    assert [name for name, _ in fake_boto3.client_calls] == ["s3", "ssm"]
    assert inner.list_buckets.calls and inner.get_parameter.calls


@pytest.mark.parametrize("missing_module", ["botocore.session", "botocore"])
def test_task_role_probe_neither_sdk_importable_reports_unchecked_false(
    monkeypatch: pytest.MonkeyPatch,
    missing_module: str,
    _no_probe_network,
):
    _setup_ecs_creds(monkeypatch)
    # Clear cached submodules too: importlib returns sys.modules children even
    # when a parent package entry is set to None.
    prefixes = (
        ("botocore", "botocore.", "boto3", "boto3.")
        if missing_module == "botocore"
        else ("botocore.session", "boto3", "boto3.")
    )
    for name in list(sys.modules):
        if any(name == p or name.startswith(p) for p in prefixes):
            monkeypatch.setitem(sys.modules, name, cast(Any, None))

    out = _probe_task_role_zero_permissions(run_token="run-token-1234567890")

    assert out["task_role_checked"] is False
    assert out["boto3_available"] is False
    assert out["reason"] == "aws_sdk_unavailable"


@pytest.mark.parametrize(
    "s3_outcome,ssm_outcome,match",
    [
        ({"ResponseMetadata": {"HTTPStatusCode": 200}}, _ecs_denied(), "allowed S3 ListBuckets"),
        (_ecs_denied(), {"ResponseMetadata": {"HTTPStatusCode": 200}}, "allowed SSM GetParameter"),
        (
            _ecs_client_error("NoSuchBucket"),
            _ecs_denied(),
            "S3 ListBuckets probe was not AccessDenied",
        ),
        (
            _ecs_client_error("InvalidAccessKeyId"),
            _ecs_denied(),
            "S3 ListBuckets probe was not AccessDenied",
        ),
        (
            _ecs_denied(),
            _ecs_client_error("ParameterNotFound"),
            "SSM GetParameter probe was not AccessDenied",
        ),
    ],
)
def test_task_role_probe_permission_allowed_or_non_denial_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    s3_outcome: Any,
    ssm_outcome: Any,
    match: str,
    _no_probe_network,
):
    _setup_ecs_creds(monkeypatch)
    fake_session = _FakeBotocoreSession(s3_outcome, ssm_outcome)
    monkeypatch.setattr("botocore.session.get_session", lambda: fake_session)

    with pytest.raises(IsolationProbeError, match=match):
        _probe_task_role_zero_permissions(run_token="run-token-1234567890")


@pytest.mark.parametrize("phase", ["s3", "ssm", "init"])
def test_task_role_probe_timeout_and_network_errors_never_count_as_denied(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    _no_probe_network,
):
    from botocore.exceptions import (
        ConnectTimeoutError,
        EndpointConnectionError,
        ReadTimeoutError,
    )

    for transport_exc in (
        ConnectTimeoutError(endpoint_url="https://s3.ca-central-1.amazonaws.com"),
        ReadTimeoutError(endpoint_url="https://ssm.ca-central-1.amazonaws.com"),
        EndpointConnectionError(endpoint_url="https://s3.ca-central-1.amazonaws.com"),
        RuntimeError("unexpected client failure"),
    ):
        _setup_ecs_creds(monkeypatch)
        fake_session = _FakeBotocoreSession(
            transport_exc if phase == "s3" else _ecs_denied(),
            transport_exc if phase == "ssm" else _ecs_denied(),
            init_error=transport_exc if phase == "init" else None,
        )
        monkeypatch.setattr("botocore.session.get_session", lambda s=fake_session: s)

        out = _probe_task_role_zero_permissions(run_token="run-token-1234567890")

        assert out["task_role_checked"] is False, f"{type(transport_exc).__name__} marked checked"
        expected_prefix = {
            "s3": "s3_probe_error:",
            "ssm": "ssm_probe_error:",
            "init": "client_init_error:",
        }[phase]
        assert out["reason"] == expected_prefix + type(transport_exc).__name__


def test_task_role_probe_credentials_uri_edge_cases(
    monkeypatch: pytest.MonkeyPatch, _no_probe_network
):
    monkeypatch.delenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", raising=False)
    assert _probe_task_role_zero_permissions(run_token="tok") == {
        "task_role_checked": False,
        "reason": "no_ecs_credentials_uri",
    }

    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "v2/no-leading-slash")
    with pytest.raises(IsolationProbeError, match="malformed"):
        _probe_task_role_zero_permissions(run_token="tok")

    _setup_ecs_creds(monkeypatch, rel_uri="/v2/creds", payload={"AccessKeyId": ""})
    with pytest.raises(IsolationProbeError, match="did not return credentials"):
        _probe_task_role_zero_permissions(run_token="tok")


@pytest.fixture(autouse=False)
def _no_probe_network(monkeypatch: pytest.MonkeyPatch):
    """Hard-stop real TCP connects so a mock leak can never reach AWS/metadata."""
    import socket

    def _blocked(*a: Any, **k: Any) -> Any:
        raise AssertionError("real socket connection attempted in task-role probe test")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


def _stub_isolation_sibling_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator.tools.shell_env import MODE_ALLOWLIST

    monkeypatch.setattr(
        "local_operator.tools.shell_env.load_policy",
        lambda: ShellEnvironmentPolicy(mode=MODE_ALLOWLIST, inherit=(), exclude=frozenset()),
    )
    monkeypatch.setattr(
        runner_mod,
        "read_prctl_int",
        lambda which: 1 if which == PR_GET_NO_NEW_PRIVS else 0,
    )
    monkeypatch.setattr(
        runner_mod,
        "_probe_child_env_and_proc",
        lambda env, token: {"child_env_clean": True, "child_proc_environ_checked": False},
    )
    monkeypatch.setattr(
        runner_mod,
        "_probe_same_uid_cannot_read_supervisor_proc",
        lambda: {"same_uid_proc_read_blocked": False},
    )
    monkeypatch.setattr(runner_mod, "_read_listening_non_loopback_ports", lambda: [])


@pytest.mark.parametrize(
    "rel_uri,aws_report,should_raise",
    [
        (
            "/v2/creds",
            {"task_role_checked": False, "boto3_available": False, "reason": "aws_sdk_unavailable"},
            True,
        ),
        (
            "/v2/creds",
            {
                "task_role_checked": False,
                "boto3_available": False,
                "reason": "s3_probe_error:ConnectTimeoutError",
            },
            True,
        ),
        (
            "/v2/creds",
            {"task_role_checked": True, "boto3_available": False, "region": "ca-central-1"},
            False,
        ),
        (None, {"task_role_checked": False, "reason": "no_ecs_credentials_uri"}, False),
    ],
)
def test_run_isolation_probes_task_role_gate_fail_closed_semantics(
    monkeypatch: pytest.MonkeyPatch,
    rel_uri: str | None,
    aws_report: dict[str, Any],
    should_raise: bool,
    _no_probe_network,
):
    _stub_isolation_sibling_probes(monkeypatch)
    if rel_uri is None:
        monkeypatch.delenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", raising=False)
    else:
        monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", rel_uri)
    monkeypatch.setattr(
        runner_mod, "_probe_task_role_zero_permissions", lambda *, run_token: dict(aws_report)
    )

    if should_raise:
        with pytest.raises(IsolationProbeError, match="did not verify permissions"):
            run_isolation_probes(
                run_token="run-token-1234567890",
                connection=_connection(),
                shared_client=_mock_shared(),
            )
    else:
        report = run_isolation_probes(
            run_token="run-token-1234567890",
            connection=_connection(),
            shared_client=_mock_shared(),
        )
        assert report["task_role_checked"] is aws_report["task_role_checked"]


def test_run_isolation_probes_real_timeout_on_ecs_aborts_gate(
    monkeypatch: pytest.MonkeyPatch, _no_probe_network
):
    from botocore.exceptions import ConnectTimeoutError

    _stub_isolation_sibling_probes(monkeypatch)
    _setup_ecs_creds(monkeypatch)
    fake_session = _FakeBotocoreSession(
        ConnectTimeoutError(endpoint_url="https://s3.ca-central-1.amazonaws.com"),
        _ecs_denied(),
    )
    monkeypatch.setattr("botocore.session.get_session", lambda: fake_session)

    with pytest.raises(IsolationProbeError, match="s3_probe_error:ConnectTimeoutError"):
        run_isolation_probes(
            run_token="run-token-1234567890",
            connection=_connection(),
            shared_client=_mock_shared(),
        )


def _patch_proc_self_environ(monkeypatch: pytest.MonkeyPatch, outcome: bytes | OSError) -> None:
    """Make only the `/proc/self/environ` read raise `outcome` or serve its bytes."""
    import builtins

    real_open = builtins.open

    def fake_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if str(file) == "/proc/self/environ":
            if isinstance(outcome, BaseException):
                raise outcome
            return io.BytesIO(outcome)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)


@pytest.mark.parametrize(
    "err",
    [
        PermissionError(13, "Permission denied"),
        FileNotFoundError(2, "No such file or directory"),
    ],
)
def test_run_isolation_probes_unreadable_proc_self_environ_does_not_abort(
    monkeypatch: pytest.MonkeyPatch, err: OSError, _no_probe_network
):
    """EACCES after PR_SET_DUMPABLE=0 is the hardening working, not a boot abort.

    Linux chowns /proc/self/environ to root 0400 once the runner is non-dumpable
    (verified above by PR_GET_DUMPABLE == 0), so its own read legitimately gets
    EACCES. The probe must treat that like the macOS ENOENT case — unmeasured —
    instead of letting the PermissionError escape and exit 1 right after the
    bootstrap 200. Window B cycler E2E hit exactly this abort.
    """
    _stub_isolation_sibling_probes(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    _patch_proc_self_environ(monkeypatch, err)
    report = run_isolation_probes(
        run_token="run-token-1234567890",
        connection=_connection(),
        shared_client=_mock_shared(),
        probe_aws=False,
    )
    assert report["prctl_verified"] is True
    assert report["proc_self_environ_clean"] is False


def test_run_isolation_probes_readable_proc_self_environ_is_verified(
    monkeypatch: pytest.MonkeyPatch, _no_probe_network
):
    _stub_isolation_sibling_probes(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    _patch_proc_self_environ(monkeypatch, b"PATH=/usr/bin\0HOME=/tmp\0")
    report = run_isolation_probes(
        run_token="run-token-1234567890",
        connection=_connection(),
        shared_client=_mock_shared(),
        probe_aws=False,
    )
    assert report["proc_self_environ_clean"] is True


@pytest.mark.parametrize(
    "leaky",
    [
        b"PATH=/usr/bin\0LOP_RUN_TOKEN=run-token-1234567890\0",
        b"PATH=/usr/bin\0RADIENT_API_KEY=sk-test\0",
        b"PATH=/usr/bin\0SOME=run-token-1234567890\0",
    ],
)
def test_run_isolation_probes_readable_proc_self_environ_leak_still_fails_closed(
    monkeypatch: pytest.MonkeyPatch, leaky: bytes, _no_probe_network
):
    """A readable environ is still checked fail-closed: the EACCES arm must not
    turn into a blanket skip when the kernel lets the read through."""
    _stub_isolation_sibling_probes(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    _patch_proc_self_environ(monkeypatch, leaky)
    with pytest.raises(IsolationProbeError, match="/proc/self/environ contains run token material"):
        run_isolation_probes(
            run_token="run-token-1234567890",
            connection=_connection(),
            shared_client=_mock_shared(),
            probe_aws=False,
        )


@pytest.mark.usefixtures("_isolated_boot_hardening")
def test_supervisor_boot_exits_nonzero_before_daemon_when_task_role_unchecked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _no_probe_network,
):
    captured: dict[str, Any] = {"start_bodies": [], "resume_bodies": [], "commands": []}
    daemon_app = _make_daemon_asgi(captured)
    loopback = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=daemon_app), base_url="http://127.0.0.1:4098"
    )
    b = _bootstrap_fixture(4188)
    control = _FakeControl(b)
    daemon_built: list[Any] = []

    _stub_isolation_sibling_probes(monkeypatch)
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "/v2/credentials/test")
    monkeypatch.setattr(
        runner_mod,
        "_probe_task_role_zero_permissions",
        lambda *, run_token: {
            "task_role_checked": False,
            "boto3_available": False,
            "reason": "aws_sdk_unavailable",
            "region": "ca-central-1",
        },
    )

    # Step 3's default path runs isolation and image probes concurrently, so
    # image probes are stubbed rather than asserted absent; the unchecked task
    # role must still fail the run closed before the daemon.
    monkeypatch.setattr(runner_mod, "run_image_probes_strict", lambda *a, **k: {"stubbed": True})

    sup = CloudRunnerSupervisor(
        shared_client=_mock_shared(),
        env={"LOP_CLOUD_SERVER_BASE_URL": "https://api.radienthq.com", "LOP_CLOUD_GENERATION": "4"},
        workspace_root=tmp_path / "workspace",
        config_dir=tmp_path / "cfg",
        control=cast(RunnerControlClient, control),
        loopback_client=loopback,
        daemon_factory=lambda pw: daemon_built.append(pw) or (_FakeDaemon(pw), daemon_app),
        probe_fn=None,
        start_servers=False,
    )

    code = asyncio.run(sup.run(token="run-token-abcdefghijklmnop", install_signals=False))

    assert code == 1 and sup.state.exit_code == 1
    assert daemon_built == []
    assert captured["start_bodies"] == [] and captured["commands"] == []
    assert not any(ep == "sync" and body.get("status") == "ready" for ep, body in control.posts)
    assert sup.relay_connector is None


def _probe_supervisor(tmp_path: Path, shared: httpx.AsyncClient) -> CloudRunnerSupervisor:
    sup = CloudRunnerSupervisor(
        shared_client=shared,
        workspace_root=tmp_path / "workspace",
        config_dir=tmp_path / "cfg",
        start_servers=False,
        skip_bootstrap_env=True,
    )
    sup._run_token = "run-token-abcdefghijklmnop"
    return sup


def test_run_probes_sync_runs_isolation_and_image_probes_concurrently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Both probes are independent; each must be in flight before either returns.

    A barrier of 2 would break (timeout) under the old sequential order, so this
    pins concurrency as well as the merged report shape.
    """
    barrier = threading.Barrier(2, timeout=5.0)
    calls: dict[str, dict[str, Any]] = {}

    def fake_isolation(**kwargs: Any) -> dict[str, Any]:
        calls["isolation"] = kwargs
        barrier.wait()
        return {"prctl_verified": True, "isolation_ok": True}

    def fake_image(run_token: str, **kwargs: Any) -> dict[str, Any]:
        calls["image"] = {"run_token": run_token, **kwargs}
        barrier.wait()
        return {"image_ok": True, "probes": ["4a"]}

    monkeypatch.setattr(runner_mod, "run_isolation_probes", fake_isolation)
    monkeypatch.setattr(runner_mod, "run_image_probes_strict", fake_image)
    shared = _mock_shared()
    sup = _probe_supervisor(tmp_path, shared)
    conn = _connection(4191)

    out = sup._run_probes_sync({"connection": conn})

    assert out == {
        "prctl_verified": True,
        "isolation_ok": True,
        "image_probes": {"image_ok": True, "probes": ["4a"]},
    }
    assert calls["isolation"] == {
        "run_token": "run-token-abcdefghijklmnop",
        "connection": conn,
        "shared_client": shared,
    }
    assert calls["image"] == {
        "run_token": "run-token-abcdefghijklmnop",
        "scratch_dir": tmp_path / "workspace" / "tmp" / "probes",
    }


def test_run_probes_sync_propagates_isolation_probe_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A failing isolation probe must still fail the run closed (exit 1)."""
    called: list[str] = []

    def failing_isolation(**kwargs: Any) -> dict[str, Any]:
        raise IsolationProbeError("probe 4f failed: ps present")

    def fake_image(*a: Any, **k: Any) -> dict[str, Any]:
        called.append("image")
        return {"image_ok": True}

    monkeypatch.setattr(runner_mod, "run_isolation_probes", failing_isolation)
    monkeypatch.setattr(runner_mod, "run_image_probes_strict", fake_image)
    sup = _probe_supervisor(tmp_path, _mock_shared())

    with pytest.raises(IsolationProbeError, match="probe 4f failed"):
        sup._run_probes_sync({"connection": _connection(4192)})
    # The pool joins its worker on exit, so the concurrent image probe ran.
    assert called == ["image"]


def test_run_probes_sync_propagates_image_probe_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An image-probe failure must propagate just like the sequential code did."""

    def fake_isolation(**kwargs: Any) -> dict[str, Any]:
        return {"isolation_ok": True}

    def failing_image(*a: Any, **k: Any) -> dict[str, Any]:
        raise IsolationProbeError("probe 4a failed: rc=1")

    monkeypatch.setattr(runner_mod, "run_isolation_probes", fake_isolation)
    monkeypatch.setattr(runner_mod, "run_image_probes_strict", failing_image)
    sup = _probe_supervisor(tmp_path, _mock_shared())

    with pytest.raises(IsolationProbeError, match="probe 4a failed"):
        sup._run_probes_sync({"connection": _connection(4193)})


def test_task_role_probe_pure_python_subprocess_never_loads_boto3(
    tmp_path: Path, _no_probe_network
):
    repo_root = Path(__file__).resolve().parents[3]
    script = r"""
import io
import json
import sys
import urllib.request

sys.modules["boto3"] = None

from botocore.exceptions import ClientError
from local_operator.remote_compute.runner import _probe_task_role_zero_permissions

class _Call:
    def __init__(self, code):
        self.code = code
        self.calls = []
    def __call__(self, **kw):
        self.calls.append(kw)
        raise ClientError({"Error": {"Code": self.code}}, "Op")

list_buckets = _Call("AccessDenied")
get_parameter = _Call("AccessDeniedException")

from types import SimpleNamespace

clients = {
    "s3": SimpleNamespace(list_buckets=list_buckets),
    "ssm": SimpleNamespace(get_parameter=get_parameter),
}
created = []

class _Session:
    def create_client(self, name, **kw):
        created.append(name)
        assert kw["aws_access_key_id"] == "subprocess-access-key"
        return clients[name]

import botocore.session
botocore.session.get_session = lambda: _Session()

class _Opener:
    def open(self, url, timeout=0):
        assert url == "http://169.254.170.2/v2/creds"
        return io.BytesIO(json.dumps({
            "AccessKeyId": "subprocess-access-key", "SecretAccessKey": "secret_test", "Token": "tok"
        }).encode())

urllib.request.build_opener = lambda *a, **k: _Opener()
import os
os.environ["AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"] = "/v2/creds"
os.environ["AWS_REGION"] = "ca-central-1"

out = _probe_task_role_zero_permissions(run_token="tok-1234567890")
assert out == {"task_role_checked": True, "boto3_available": False, "region": "ca-central-1"}, out
assert sys.modules["boto3"] is None
assert created == ["s3", "ssm"]
assert len(list_buckets.calls) == 1 and len(get_parameter.calls) == 1
import local_operator
assert local_operator.__file__.startswith(sys.argv[1] + os.sep), local_operator.__file__
print("RESULT:" + json.dumps(out))
"""
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path),
        "PYTHONPATH": str(repo_root),
        "AWS_EC2_METADATA_DISABLED": "true",
        "NO_PROXY": "*",
        "no_proxy": "*",
    }
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(repo_root)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT:"))
    assert json.loads(line.split(":", 1)[1]) == {
        "task_role_checked": True,
        "boto3_available": False,
        "region": "ca-central-1",
    }


@pytest.fixture
def _isolated_daemon_env(tmp_path: Path):
    keys = (
        "TMPDIR",
        "LOCAL_OPERATOR_CONFIG_DIR",
        "RADIENT_API_BASE_URL",
        "RADIENT_API_KEY",
        "LOP_CLOUD_WORKSPACE",
    )
    # Step 5 exports to the real process even with an injected supervisor env.
    # Depend on tmp_path so we restore after the test's own cleanup assertions
    # but before pytest deletes the workspace that TMPDIR now points into.
    before = {key: os.environ.get(key) for key in keys}
    with pytest.MonkeyPatch.context() as env:
        for key, value in before.items():
            # A bare delenv on an absent key records no undo for later exports.
            env.setenv(key, value or "")
            if value is None:
                env.delenv(key)
        yield
    assert not [key for key, value in before.items() if os.environ.get(key) != value]


@pytest.mark.usefixtures("_isolated_daemon_env")
def test_step5_exports_cloud_workspace_root_for_the_spawn_gate(tmp_path):
    """The daemon's spawn gate admits HOME + TMPDIR; in the cloud task those are
    /workspace/home and /workspace/tmp while the desktop starts sessions in the
    runner's workspace root. Step 5 must export LOP_CLOUD_WORKSPACE with the
    supervisor's own workspace_root BEFORE the daemon factory builds the app."""

    workspace = tmp_path / "workspace"
    seen: dict[str, Any] = {}

    def factory(password: str) -> tuple[Any, Any]:
        seen["password"] = password
        seen["workspace"] = os.environ.get("LOP_CLOUD_WORKSPACE")
        seen["tmpdir"] = os.environ.get("TMPDIR")
        return SimpleNamespace(password=None), None

    sup = CloudRunnerSupervisor(
        shared_client=_mock_shared(),
        workspace_root=workspace,
        config_dir=tmp_path / "config",
        daemon_factory=factory,
        start_servers=False,
        skip_bootstrap_env=True,
    )
    asyncio.run(sup._step5_start_mobile_daemon())
    assert seen["workspace"] == str(workspace)
    assert os.environ["LOP_CLOUD_WORKSPACE"] == str(workspace)
    assert seen["tmpdir"] == str(workspace / "tmp")
    assert seen["password"] == sup._mobile_password


# -- Daemon SSE projections drive active_turn and the turn-end mirror ---------


def _projection_block(streaming: bool, *, session_id: str = "abcdef123456") -> str:
    """A daemon-shaped SSE block from GET /api/sessions/{id}/events.

    The daemon emits only `projection` / `projection_delta` / `unchanged`
    frames; the turn state rides the projection's own `streaming` boolean.
    """
    payload = {
        "session_id": session_id,
        "kind": "daemon",
        "streaming": streaming,
        "stop_reason": "",
    }
    return "event: projection\ndata: " + json.dumps(payload, separators=(",", ":")) + "\n\n"


class _HistoryLoopback:
    """Minimal loopback double: answers the turn-end history read."""

    def __init__(self) -> None:
        self.gets: list[tuple[str, dict[str, Any] | None]] = []

    async def get(self, url: str, **kwargs: Any) -> Any:
        self.gets.append((url, kwargs.get("params")))

        class _Resp:
            status_code = 200

            def json(self) -> dict[str, Any]:
                return {"messages": [{"role": "assistant", "text": "hi"}]}

        return _Resp()


def _supervisor_for_sse(
    tmp_path: Path, loopback: Any
) -> tuple[CloudRunnerSupervisor, _FakeControl]:
    (tmp_path / "workspace").mkdir(parents=True, exist_ok=True)
    ctl = _FakeControl(_bootstrap_fixture(4188))
    sup = CloudRunnerSupervisor(
        shared_client=_mock_shared(),
        workspace_root=tmp_path / "workspace",
        config_dir=tmp_path / "cfg",
        control=cast(RunnerControlClient, ctl),
        loopback_client=cast(httpx.AsyncClient, loopback),
        start_servers=False,
        skip_bootstrap_env=True,
    )
    sup.state.daemon_session_id = "abcdef123456"
    sup.state.cloud_session_id = "cs-1"
    sup.state.active_generation = 4
    return sup, ctl


def test_daemon_projection_streaming_edges_drive_active_turn_and_turn_end_mirror(tmp_path):
    """Window B retry #9: active_turn latched True at dispatch and never
    cleared because the daemon only emits `event: projection` frames. The
    projection's `streaming` boolean drives the turn now: false->true is a
    turn start, true->false runs the turn-end mirror/snapshot path."""
    loopback = _HistoryLoopback()
    sup, ctl = _supervisor_for_sse(tmp_path, loopback)

    async def go():
        # Idle seed projection: nothing to do.
        await sup._handle_daemon_sse_block(_projection_block(False))
        assert sup.state.active_turn is False
        assert ctl.posts == []

        # false -> true: the daemon started streaming; the turn is active.
        await sup._handle_daemon_sse_block(_projection_block(True))
        assert sup.state.active_turn is True
        assert ctl.posts == []

        # More streaming repaints are not edges: no mirror, no snapshot.
        await sup._handle_daemon_sse_block(_projection_block(True))
        assert sup.state.active_turn is True
        assert ctl.posts == []

        # true -> false: turn ended — the passive turn mirror runs and commits.
        await sup._handle_daemon_sse_block(_projection_block(False))
        assert sup.state.active_turn is False
        assert sup.state.mirror_committed is True
        assert sup.state.snapshot_dirty is True
        assert sup.state.turn_counter == 1
        assert [ep for ep, _ in ctl.posts] == ["sync"]
        mirrored = ctl.posts[-1][1]
        assert mirrored["messages_tail"] == [{"role": "assistant", "text": "hi"}]
        assert mirrored["mirror_committed"] is True
        assert loopback.gets and loopback.gets[-1][0].endswith("/history")
        assert "active-turn-0" in sup._seen_turn_end_keys

        # A repeated streaming:false projection is not a second turn end.
        await sup._handle_daemon_sse_block(_projection_block(False))
        assert sup.state.turn_counter == 1
        assert len(ctl.posts) == 1

        # The next turn's edges mirror again.
        await sup._handle_daemon_sse_block(_projection_block(True))
        assert sup.state.active_turn is True
        await sup._handle_daemon_sse_block(_projection_block(False))
        assert sup.state.active_turn is False
        assert sup.state.turn_counter == 2
        assert len(ctl.posts) == 2

    asyncio.run(go())


def test_projection_false_after_optimistic_dispatch_is_not_a_turn_end(tmp_path):
    """Step 8 sets active_turn=True when it dispatches a prompt; the first seed
    projection can still say streaming:false before the turn begins. That gap
    clears active_turn without running the mirror path; the real turn's edges
    then drive it."""
    loopback = _HistoryLoopback()
    sup, ctl = _supervisor_for_sse(tmp_path, loopback)
    sup.state.active_turn = True  # step 8 dispatch set it optimistically

    async def go():
        await sup._handle_daemon_sse_block(_projection_block(False))
        assert sup.state.active_turn is False
        assert ctl.posts == []
        assert sup.state.turn_counter == 0

        await sup._handle_daemon_sse_block(_projection_block(True))
        assert sup.state.active_turn is True
        await sup._handle_daemon_sse_block(_projection_block(False))
        assert sup.state.active_turn is False
        assert sup.state.turn_counter == 1
        assert [ep for ep, _ in ctl.posts] == ["sync"]

    asyncio.run(go())


def test_recover_completed_projection_without_streaming_edge(tmp_path):
    """A short command can finish before the supervisor opens its first SSE."""
    sup, ctl = _supervisor_for_sse(tmp_path, _HistoryLoopback())
    sup.state.active_turn = True

    def terminal(row_id):
        return "event: projection\ndata: " + json.dumps(
            {
                "streaming": False,
                "stop_reason": "completed",
                "transcript": [{"id": row_id, "kind": "assistant", "final": True}],
            }
        )

    async def go():
        # An idle seed before dispatch is not a result. A terminal repaint is.
        await sup._handle_daemon_sse_block(_projection_block(False))
        assert not ctl.posts
        await sup._handle_daemon_sse_block(terminal("first"))
        await sup._handle_daemon_sse_block(terminal("first"))
        assert [ep for ep, _ in ctl.posts] == ["sync"]
        assert not sup.state.active_turn
        # A subsequent turn can also finish entirely during a reconnect.
        await sup._handle_daemon_sse_block(terminal("second"))
        assert sup.state.turn_counter == 2
        assert len(ctl.posts) == 2

    asyncio.run(go())


def test_terminal_notice_retries_a_history_race(tmp_path, monkeypatch):
    attempts = []

    def handle(request: httpx.Request):
        attempts.append(request.url.path)
        if len(attempts) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"entries": [{"kind": "notice", "terminal": True}]})

    async def go():
        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:4098", transport=httpx.MockTransport(handle)
        ) as http:
            sup, ctl = _supervisor_for_sse(tmp_path, http)

            async def retry(_: float):
                assert not sup.state.mirror_committed and not ctl.posts

            monkeypatch.setattr(sup, "_interruptible_sleep", retry)
            terminal = "event: projection\ndata: " + json.dumps(
                {
                    "streaming": False,
                    "stop_reason": "aborted",
                    "transcript": [{"id": "err-123", "kind": "notice", "terminal": True}],
                }
            )
            await sup._handle_daemon_sse_block(terminal)
            await sup._handle_daemon_sse_block(terminal)
            assert sup.state.mirror_committed and len(ctl.posts) == 1
            assert len(attempts) == 2

    asyncio.run(go())


def test_drain_mirrors_daemon_entries_and_aborts_running_turn(tmp_path):
    """The drain path uses the same daemon history and command dialect as live."""
    seen = []

    def handle(request: httpx.Request):
        if request.url.path.endswith("/command"):
            seen.append(json.loads(request.content)["op"])
            return httpx.Response(200, json={"ok": True})
        assert request.url.path.endswith("/history")
        return httpx.Response(
            200, json={"entries": [{"id": "a", "kind": "assistant", "text": "done"}]}
        )

    async def go():
        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:4098", transport=httpx.MockTransport(handle)
        ) as http:
            sup, ctl = _supervisor_for_sse(tmp_path, http)
            sup.state.active_turn = True
            sup.turn_drain_wait_s = 0
            await sup._perform_drain()
            assert seen == ["abort"]
            assert any(
                payload.get("messages_tail") == [{"id": "a", "kind": "assistant", "text": "done"}]
                for ep, payload in ctl.posts
                if ep == "sync"
            )

    asyncio.run(go())


def test_explicit_turn_event_names_still_drive_active_turn(tmp_path):
    """Compatibility: explicit turn_* SSE names still start and end a turn."""
    loopback = _HistoryLoopback()
    sup, ctl = _supervisor_for_sse(tmp_path, loopback)

    async def go():
        await sup._handle_daemon_sse_block(
            'event: turn_start\ndata: {"type": "turn_start", "turn_id": "t-1"}'
        )
        assert sup.state.active_turn is True
        await sup._handle_daemon_sse_block(
            'event: turn_end\ndata: {"type": "turn_end", "turn_id": "t-1"}'
        )
        assert sup.state.active_turn is False
        assert sup.state.turn_counter == 1
        assert [ep for ep, _ in ctl.posts] == ["sync"]

    asyncio.run(go())


class _SSELoopback(_HistoryLoopback):
    """Loopback double for _mirror_sse_loop: one stream that feeds blocks and ends."""

    def __init__(self, sup: CloudRunnerSupervisor, lines: list[str]) -> None:
        super().__init__()
        self._sup = sup
        self._lines = lines
        self.params: dict[str, Any] | None = None

    def stream(self, method: str, path: str, **kwargs: Any) -> Any:
        self.params = dict(kwargs.get("params") or {})
        outer = self

        class _Ctx:
            async def __aenter__(self) -> Any:
                class _Resp:
                    status_code = 200

                    async def aiter_lines(self):
                        for line in outer._lines:
                            yield line
                        outer._sup.state.terminal = True

                return _Resp()

            async def __aexit__(self, *exc: Any) -> bool:
                return False

        return _Ctx()


def test_mirror_sse_loop_asks_for_full_projections_and_drives_turn_state(tmp_path):
    """The loop must not request delta frames: a `projection_delta` lacks the
    full projection's fields, so turn state reads full `projection` frames."""
    sup, ctl = _supervisor_for_sse(tmp_path, _HistoryLoopback())
    lines = [
        "event: projection",
        'data: {"session_id":"abcdef123456","kind":"daemon","streaming":true,"stop_reason":""}',
        "",
        "event: projection",
        'data: {"session_id":"abcdef123456","kind":"daemon","streaming":false,"stop_reason":""}',
        "",
    ]
    sse = _SSELoopback(sup, lines)
    sup._loopback_client = cast(httpx.AsyncClient, sse)

    asyncio.run(sup._mirror_sse_loop())

    # Exactly `tail=100`: a `delta=1` request would emit projection_delta
    # frames without the full projection's `streaming` field.
    assert sse.params == {"tail": "100"}
    assert sup.state.active_turn is False
    assert sup.state.turn_counter == 1
    assert [ep for ep, _ in ctl.posts] == ["sync"]
    assert sse.gets and sse.gets[-1][0].endswith("/history")


# -- Gateway max_stream_seconds + connector_ready lambda --------------------


def test_gateway_max_stream_seconds_default_and_runner_and_use_sites():
    assert MAX_STREAM_SECONDS == 60
    src = (Path(__file__).resolve().parents[3] / "local_operator/tunnels/gateway.py").read_text()
    assert "time.monotonic() + self.max_stream_seconds" in src
    assert "timeout=self.max_stream_seconds" in src
    import inspect

    sig = inspect.signature(Gateway.__init__)
    p = sig.parameters["max_stream_seconds"]
    assert p.default is None
    assert p.kind == inspect.Parameter.KEYWORD_ONLY


def test_gateway_construction_lease_and_connector_lambdas(tmp_path: Path):

    captured_gw = {}
    captured_rc = {}

    class FakeGateway:
        def __init__(self, connection, client, **kwargs):
            self.revoked = False
            self.authorized_until = 0.0
            self.kwargs = kwargs
            self.max_stream_seconds = kwargs["max_stream_seconds"]
            captured_gw.update(kwargs)

        def authorize(self):
            self.authorized_until = time.monotonic() + 30.0

        def app(self):
            async def app(scope, receive, send):
                assert scope["type"] == "http"
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [(b"content-type", b"application/json")],
                    }
                )
                await send(
                    {"type": "http.response.body", "body": b'{"ok":true,"transport":"relay"}'}
                )

            return app

    class FakeRelay:
        def __init__(self, grant, **kwargs):
            self.grant = grant
            self.kwargs = kwargs
            self._connected = False
            captured_rc.update(kwargs)

        @property
        def connected(self) -> bool:
            return self._connected  # property — NEVER a method

        async def run(self):
            return None

        async def close(self):
            return None

    sup = CloudRunnerSupervisor(
        shared_client=_mock_shared(),
        gateway_factory=lambda conn, client, **kw: FakeGateway(conn, client, **kw),
        connector_factory=lambda grant, **kw: FakeRelay(grant, **kw),
        start_servers=False,
        skip_bootstrap_env=True,
    )
    sup._mobile_password = "in-memory-pw"
    conn = _connection(gateway_port=4100)
    b = {
        "connection": conn,
        "relay": _relay_block(),
        "gateway_port": 4100,
        "cloud_session_id": "cs-1",
        "active_generation": 1,
    }

    async def go():
        await sup._step6_start_gateway(b)
        # Before step 7 sets relay_connector, connector_ready lambda must be False.
        ready_fn = captured_gw["connector_ready"]
        assert callable(ready_fn)
        assert ready_fn() is False
        assert captured_gw["connector_transport"]() == "relay"
        assert sup.gateway.max_stream_seconds == 1800

        await sup._step7_start_relay(b)
        rc = sup.relay_connector
        assert rc.kwargs["name"] == "cloud-runner"
        assert (
            rc.kwargs["version"] == conn["tunnel"]["version"]
        )  # tunnel version, never connection['version']
        assert rc.kwargs["gateway_port"] == 4100
        assert rc.kwargs["gateway_host"] == "127.0.0.1"
        assert rc.kwargs["tunnel_id"] == conn["tunnel"]["id"]
        assert isinstance(rc.grant, RelayGrant)

        # False when `.connected` property is False (catches connected() bugs).
        assert ready_fn() is False
        rc._connected = True
        assert ready_fn() is True
        sup.state.supervisor_stopping = True
        assert ready_fn() is False

    asyncio.run(go())


def _fresh_relay_body() -> dict[str, Any]:
    """A 200 refresh body whose grant is minted when the cell actually runs.

    The grant TTL is relative to mint time by contract, so a block built in the
    ``parametrize`` list would pin ``expires_at`` to module import: a sharded
    CI session imports the module long before a late cell executes, the ten
    minute TTL lapses while the shard is still working, and the contract check
    "a freshly minted grant expires in the future" turns into a wall-clock
    race. Hand the test a factory instead and mint the block inside it.
    """
    return {"relay": _relay_block()}


# -- refresh_grant contract (never None / dict on error, exact status kwarg) -


@pytest.mark.parametrize(
    "status,body,raises,exp_status",
    [
        (200, _fresh_relay_body, False, None),
        (200, {"relay": None}, True, 200),
        (200, {}, True, 200),
        (200, {"relay": "not-a-dict"}, True, 200),
        (401, {"msg": "revoked-token-secret-detail"}, True, 401),
        (403, {"code": "forbidden"}, True, 403),
        (429, {"error": "rate"}, True, 429),
        (503, {"error": "busy"}, True, 503),
    ],
)
def test_refresh_grant_contract(status, body, raises, exp_status):
    # The fresh-grant cell carries a factory, not a literal body: mint it now
    # so ``expires_at`` is measured against the moment this cell runs.
    if callable(body):
        body = body()

    class FakeControl:
        async def post(self, endpoint, body_arg=None, timeout=20.0):
            assert endpoint == "connector-refresh"
            return status, body, 2.5

    sup = CloudRunnerSupervisor(
        shared_client=_mock_shared(),
        control=cast(RunnerControlClient, FakeControl()),
        start_servers=False,
        skip_bootstrap_env=True,
    )

    async def go():
        if not raises:
            g = await sup.refresh_grant()
            assert isinstance(g, RelayGrant)
            assert not isinstance(g, dict)
            assert g.expires_at > time.time()
            return
        with pytest.raises(RequestFailed) as ei:
            await sup.refresh_grant()
        err = ei.value
        assert err.status == exp_status
        assert isinstance(err.status, int)
        # Never leak server body or token text into message:
        assert "revoked-token-secret-detail" not in str(err)
        assert "connector grant refresh" in str(err)

    asyncio.run(go())


def test_refresh_grant_network_error_raises_status_zero():
    class FailingControl:
        async def post(self, endpoint, body_arg=None, timeout=20.0):
            raise httpx.ConnectError("connection refused with bearer secret")

    sup = CloudRunnerSupervisor(
        shared_client=_mock_shared(),
        control=cast(RunnerControlClient, FailingControl()),
        start_servers=False,
        skip_bootstrap_env=True,
    )

    async def go():
        with pytest.raises(RequestFailed) as ei:
            await sup.refresh_grant()
        assert ei.value.status == 0
        assert "bearer" not in str(ei.value)
        assert "connection refused" not in str(ei.value)

    asyncio.run(go())


# -- Step 2 validate_bootstrap generation & 3-way gateway_port gates --------


def test_validate_bootstrap_generation_and_three_way_port_checks():
    sup = CloudRunnerSupervisor(start_servers=False, skip_bootstrap_env=True)
    b = {
        "connection": _connection(4100),
        "relay": _relay_block(),
        "gateway_port": 4100,
        "cloud_session_id": "cs-123",
        "active_generation": 3,
    }
    assert sup.validate_bootstrap(b, 3)["gateway_port"] == 4100
    with pytest.raises(RunnerBootError):
        sup.validate_bootstrap(b, 4)  # generation mismatch
    bad1 = json.loads(json.dumps(b))
    bad1["connection"]["tunnel"]["gateway_port"] = 4098
    with pytest.raises(RunnerBootError):
        sup.validate_bootstrap(bad1, 3)  # tunnel gateway_port != top-level gateway_port
    bad2 = json.loads(json.dumps(b))
    bad2["gateway_port"] = 4098
    bad2["connection"]["gateway_port"] = 4098
    bad2["connection"]["tunnel"]["gateway_port"] = 4098
    with pytest.raises(RunnerBootError):
        sup.validate_bootstrap(bad2, 3)  # 4098 mobile daemon port refused for gateway


# -- Full supervisor run() lifecycle over loopback ASGI HTTP -----------------


class _FakeDaemon:
    def __init__(self, password: str):
        self.password = password


def _make_daemon_asgi(
    captured: dict[str, Any], sid: str = "abcdef123456", *, pid: int | None = None
):
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    async def healthz(request):
        return JSONResponse({"ok": True})

    async def start_session(request):
        body = await request.json()
        captured["start_bodies"].append(body)
        return JSONResponse({"ok": True, "session_id": sid, **({"pid": pid} if pid else {})})

    async def resume_session(request):
        body = await request.json()
        captured["resume_bodies"].append(body)
        return JSONResponse(
            {"ok": True, "session_id": body["session_id"], "pid": 1234, "starting": True}
        )

    async def command(request):
        body = await request.json()
        captured["commands"].append(body)
        return JSONResponse({"ok": True})

    async def list_sessions(request):
        return JSONResponse({"sessions": [{"id": sid}]})

    return Starlette(
        routes=[
            Route("/healthz", healthz),
            Route("/api/sessions/start", start_session, methods=["POST"]),
            Route("/api/sessions/resume", resume_session, methods=["POST"]),
            Route("/api/sessions", list_sessions, methods=["GET"]),
            Route("/api/sessions/{session_id}/command", command, methods=["POST"]),
        ]
    )


class _FakeControl:
    def __init__(self, bootstrap: dict[str, Any]):
        self.bootstrap = bootstrap
        self.posts: list[tuple[str, dict[str, Any]]] = []

    async def fetch_bootstrap(self):
        return self.bootstrap

    async def post(self, endpoint: str, body: dict[str, Any] | None = None, timeout: float = 30.0):
        b = dict(body or {})
        self.posts.append((endpoint, b))
        if endpoint == "sync":
            return 200, {"ok": True}, None
        if endpoint == "heartbeat":
            return 200, {"ok": True}, None
        if endpoint == "snapshot-url":
            if b.get("op") == "put":
                return 503, {"error": "unavailable"}, None
            return 503, {}, None
        if endpoint == "drain-complete":
            return 200, {"ok": True}, None
        return 200, {"ok": True}, None


def _bootstrap_fixture(gateway_port: int = 4188) -> dict[str, Any]:
    return {
        "connection": _connection(gateway_port),
        "relay": _relay_block(),
        "gateway_port": gateway_port,
        "cloud_session_id": "cloud-sess-1",
        "active_generation": 4,
        "target_pool": "spot",
        "session_config": {"model_id": "anthropic/claude-sonnet-4", "cwd": "/workspace"},
        "latest_snapshot": {
            "workspace_snapshot_id": None,
            "session_snapshot_id": None,
            "workspace_sha256": None,
            "session_sha256": None,
        },
        "last_mirror_cursor": "",
        "queued_commands": [
            {"command_id": "cmd-two", "text": "second", "seq": 2},
            {"command_id": "cmd-one", "text": "first", "seq": 1},
        ],
        "server_time": time.time(),
        "deadline_at": time.time() + 3600,
    }


@pytest.mark.parametrize("connected", [True, False])
def test_first_prompt_ack_and_effort_on_ready(tmp_path, connected):
    """One control POST on the fast path; never defer an ack across a relay wait."""
    captured: dict[str, Any] = {"start_bodies": [], "resume_bodies": [], "commands": []}
    bootstrap = _bootstrap_fixture(4188)
    bootstrap["queued_commands"] = bootstrap["queued_commands"][:1]
    bootstrap["session_config"]["effort"] = "high"

    async def go():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_make_daemon_asgi(captured)),
            base_url="http://127.0.0.1:4098",
        ) as http:
            sup, ctl = _supervisor_for_sse(tmp_path, http)
            sup.relay_connector = SimpleNamespace(connected=connected)
            await sup._step8_start_session_and_drain(bootstrap)
            assert captured["start_bodies"][0]["effort"] == "high"
            assert captured["start_bodies"][0]["model_id"] == "anthropic/claude-sonnet-4"
            assert len(ctl.posts) == (1 if connected else 2)
            assert ctl.posts[-1][1]["status"] == "ready"
            assert ctl.posts[0][1]["delivered_command_ids"] == ["cmd-two"]
            assert not sup.state.delivered_pending_ack

    asyncio.run(go())


@pytest.mark.usefixtures("_isolated_boot_hardening", "_isolated_daemon_env")
def test_full_runner_lifecycle_strict_order_ready_and_seq_drain(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.INFO, logger="local_operator.remote_compute.runner")
    captured: dict[str, Any] = {"start_bodies": [], "resume_bodies": [], "commands": []}
    daemon_app = _make_daemon_asgi(captured)
    loopback = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=daemon_app), base_url="http://127.0.0.1:4098"
    )
    b = _bootstrap_fixture(4188)
    control = _FakeControl(b)
    order: list[str] = []
    seen_at_step5: dict[str, Any] = {}

    def make_daemon(pw):
        order.append("step5")
        seen_at_step5["api_key"] = os.environ.get("RADIENT_API_KEY")
        seen_at_step5["api_base"] = os.environ.get("RADIENT_API_BASE_URL")
        bash_env = child_environment(
            ShellEnvironmentPolicy(mode="allowlist", inherit=(), exclude=frozenset()),
            parent=dict(os.environ),
        )
        seen_at_step5["bash_keys"] = set(bash_env)
        return _FakeDaemon(pw), daemon_app

    def tracking_probe(**kwargs):
        order.append("probes")
        return {"ok": True}

    monkeypatch_env = {
        "LOP_CLOUD_SERVER_BASE_URL": "https://api.radienthq.com",
        "LOP_CLOUD_SESSION_ID": "cloud-sess-1",
        "LOP_CLOUD_GENERATION": "4",
    }
    sup = CloudRunnerSupervisor(
        shared_client=_mock_shared(),
        env=monkeypatch_env,
        workspace_root=tmp_path / "workspace",
        config_dir=tmp_path / "cfg",
        control=cast(RunnerControlClient, control),
        loopback_client=loopback,
        daemon_factory=make_daemon,
        probe_fn=tracking_probe,
        start_servers=False,
    )
    # Wrap step 4 to record call order (empty latest_snapshot returns fresh).
    real_step4 = sup._step4_restore_snapshots

    async def step4_wrap(bootstrap: dict[str, Any]) -> str:
        order.append("step4")
        return await real_step4(bootstrap)

    setattr(sup, "_step4_restore_snapshots", step4_wrap)

    sup.turn_drain_wait_s = 0.2

    async def scenario():
        task = asyncio.create_task(
            sup.run(token="run-token-abcdefghijklmnop", install_signals=False)
        )
        # Wait until ready sync lands.
        for _ in range(200):
            if any(ep == "sync" and body.get("status") == "ready" for ep, body in control.posts):
                break
            await asyncio.sleep(0.02)
        sup.state.begin_drain("sigterm")
        code = await asyncio.wait_for(task, timeout=25.0)
        await loopback.aclose()
        if sup._shared_client is not None:
            await sup._shared_client.aclose()
        return code

    code = asyncio.run(scenario())

    assert code == 0
    assert seen_at_step5["api_key"] == "run-token-abcdefghijklmnop"
    assert seen_at_step5["api_base"] == "https://api.radienthq.com/v1"
    assert "RADIENT_API_KEY" not in seen_at_step5["bash_keys"]
    assert "RADIENT_API_BASE_URL" not in seen_at_step5["bash_keys"]
    assert "RADIENT_API_KEY" not in os.environ
    assert order[:2] == ["probes", "step4"], order

    # Step 8 start body exact allowlist:
    assert len(captured["start_bodies"]) == 1
    sb = captured["start_bodies"][0]
    assert set(sb.keys()) <= {
        "create_request_id",
        "cwd",
        "provider",
        "model_id",
        "effort",
        "accept_starting",
    }
    assert "session_id" not in sb and "images" not in sb
    uuid.UUID(sb["create_request_id"])
    assert sb["provider"] == "radient" and sb["model_id"] == "anthropic/claude-sonnet-4"

    # Queued commands dispatched in seq order (1 then 2), op=prompt, delivery=queue.
    prompt_cmds = [c for c in captured["commands"] if c.get("op") == "prompt"]
    assert [c["text"] for c in prompt_cmds] == ["first", "second"]
    for c in prompt_cmds:
        assert c["delivery"] == "queue"
    for c in captured["commands"]:
        if c.get("op") != "prompt":
            assert c["op"] == "abort" and "text" not in c

    # Ready sync reported AFTER session exists, with acked delivered_command_ids.
    ready_syncs = [
        body for ep, body in control.posts if ep == "sync" and body.get("status") == "ready"
    ]
    assert len(ready_syncs) >= 1
    rs = ready_syncs[0]
    assert rs["daemon_session_id"] == "abcdef123456"
    assert rs["active_generation"] == 4
    assert rs["restore_state"] == "fresh"
    assert set(rs["delivered_command_ids"]) == {"cmd-one", "cmd-two"}

    # Drain posted drain-complete & exited cleanly, gateway revoked.
    drain_syncs = [
        body
        for ep, body in control.posts
        if ep == "sync" and body.get("status") == "drain-complete"
    ]
    assert drain_syncs
    assert sup.gateway.revoked is True

    # Phase timing is observable from INFO logs in order and never carries the
    # run token.
    messages = [
        r.getMessage() for r in caplog.records if r.name == "local_operator.remote_compute.runner"
    ]
    phases = [m.split()[2] for m in messages if m.startswith("runner phase ")]
    assert phases == [
        "step2_bootstrap",
        "step3_probes",
        "step4_restore",
        "step4b_repo",
        "step4c_profile",
        "step5_daemon",
        "step6_gateway",
        "step7_relay",
        "step8_ready",
    ]
    ready_line = next(m for m in messages if m.startswith("runner ready in "))
    assert ready_line.endswith("s") and ready_line.split()[3].endswith("s")
    assert "run-token-abcdefghijklmnop" not in caplog.text


@pytest.mark.usefixtures("_isolated_boot_hardening")
def test_probe_failure_aborts_before_daemon_or_session_or_relay(tmp_path: Path):
    captured: dict[str, Any] = {"start_bodies": [], "resume_bodies": [], "commands": []}
    daemon_app = _make_daemon_asgi(captured)
    loopback = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=daemon_app), base_url="http://127.0.0.1:4098"
    )
    b = _bootstrap_fixture(4189)
    control = _FakeControl(b)
    daemon_built = []

    def failing_probe(**kwargs):
        raise IsolationProbeError("probe 4f failed: ps present")

    sup = CloudRunnerSupervisor(
        shared_client=_mock_shared(),
        env={"LOP_CLOUD_SERVER_BASE_URL": "https://api.radienthq.com", "LOP_CLOUD_GENERATION": "4"},
        workspace_root=tmp_path / "workspace",
        config_dir=tmp_path / "cfg",
        control=cast(RunnerControlClient, control),
        loopback_client=loopback,
        daemon_factory=lambda pw: daemon_built.append(pw) or (_FakeDaemon(pw), daemon_app),
        probe_fn=failing_probe,
        start_servers=False,
    )

    code = asyncio.run(sup.run(token="run-token-abcdefghijklmnop", install_signals=False))
    assert code != 0
    assert daemon_built == [], "mobile daemon constructed despite failed isolation probes!"
    assert captured["start_bodies"] == [] and captured["commands"] == []
    assert not any(ep == "sync" and body.get("status") == "ready" for ep, body in control.posts)
    assert sup.relay_connector is None


def test_heartbeat_401_revokes_immediately_and_never_reauthorizes():
    class RevokedControl:
        async def post(self, endpoint, body=None, timeout=30.0):
            return 401, {}, None

    sup = CloudRunnerSupervisor(
        shared_client=_mock_shared(),
        control=cast(RunnerControlClient, RevokedControl()),
        start_servers=False,
        skip_bootstrap_env=True,
    )
    sup._run_token = "tok"
    sup.state.cloud_session_id = "cs"
    sup.state.active_generation = 1
    sup.state.supervisor_stopping_mirror_skip = False

    async def go():
        await sup._step6_start_gateway({"connection": _connection(4190)})
        assert sup.gateway.authorized_until > time.monotonic()
        # Run one iteration of heartbeat body logic by cancelling loop quickly:
        task = asyncio.create_task(sup._heartbeat_loop())
        for _ in range(50):
            if sup.state.drain_event.is_set():
                break
            await asyncio.sleep(0.02)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        assert sup.state.drain_event.is_set()
        assert sup.gateway.revoked is True
        assert sup.state.terminal is True

    asyncio.run(go())


def test_strip_set_cookie_middleware_removes_cookies():
    from local_operator.remote_compute.runner import StripSetCookieMiddleware

    async def inner(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"set-cookie", b"lop_mobile=secret; HttpOnly"),
                    (b"content-type", b"application/json"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": b"{}"})

    app = StripSetCookieMiddleware(inner)
    seen = {}

    async def run():
        async def recv():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def snd(msg):
            if msg["type"] == "http.response.start":
                seen.update(dict(msg["headers"]))

        await app({"type": "http", "method": "GET", "path": "/", "headers": []}, recv, snd)

    asyncio.run(run())
    assert b"set-cookie" not in {k.lower() for k in seen}
    assert seen.get(b"content-type") == b"application/json"


# -- Credential leases (design §4.7, slice S2) -------------------------------


class _LeaseControl:
    """`_FakeControl` plus the `credentials` endpoint (status/payload configurable)."""

    def __init__(
        self,
        bootstrap: dict[str, Any],
        *,
        credentials_status: int = 200,
        credentials_payload: dict[str, Any] | None = None,
    ):
        self._inner = _FakeControl(bootstrap)
        self.bootstrap = bootstrap
        self.credentials_status = credentials_status
        self.credentials_payload = credentials_payload
        self.posts = self._inner.posts

    async def fetch_bootstrap(self):
        return self.bootstrap

    async def post(self, endpoint: str, body: dict[str, Any] | None = None, timeout: float = 30.0):
        if endpoint == "credentials":
            self.posts.append((endpoint, dict(body or {})))
            if self.credentials_status != 200:
                return self.credentials_status, None, None
            return 200, self.credentials_payload or {"leases": [], "revoked": []}, None
        return await self._inner.post(endpoint, body, timeout=timeout)


class _PostOnlyControl:
    """Minimal control double for the credential-lease loop."""

    def __init__(self, status: int, payload: dict[str, Any] | None = None):
        self.status = status
        self.payload = payload
        self.posts: list[tuple[str, dict[str, Any]]] = []

    async def post(self, endpoint: str, body: dict[str, Any] | None = None, timeout: float = 30.0):
        self.posts.append((endpoint, dict(body or {})))
        if endpoint == "credentials":
            return self.status, self.payload, None
        return 200, {"ok": True}, None


def _lease_supervisor(tmp_path: Path, control: Any = None) -> CloudRunnerSupervisor:
    return CloudRunnerSupervisor(
        env={},
        workspace_root=tmp_path / "ws",
        config_dir=tmp_path / "cfg",
        control=control,
        start_servers=False,
        skip_bootstrap_env=True,
    )


@pytest.mark.usefixtures("_isolated_boot_hardening", "_isolated_daemon_env")
def test_credential_lease_404_does_not_fail_boot(tmp_path: Path):
    captured: dict[str, Any] = {"start_bodies": [], "resume_bodies": [], "commands": []}
    daemon_app = _make_daemon_asgi(captured)
    loopback = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=daemon_app), base_url="http://127.0.0.1:4098"
    )
    b = _bootstrap_fixture(4188)
    control = _LeaseControl(b, credentials_status=404)
    env = {
        "LOP_CLOUD_SERVER_BASE_URL": "https://api.radienthq.com",
        "LOP_CLOUD_SESSION_ID": "cloud-sess-1",
        "LOP_CLOUD_GENERATION": "4",
    }
    sup = CloudRunnerSupervisor(
        shared_client=_mock_shared(),
        env=env,
        workspace_root=tmp_path / "workspace",
        config_dir=tmp_path / "cfg",
        control=cast(RunnerControlClient, control),
        loopback_client=loopback,
        daemon_factory=lambda pw: (_FakeDaemon(pw), daemon_app),
        probe_fn=lambda **kwargs: {"ok": True},
        start_servers=False,
    )
    sup.turn_drain_wait_s = 0.2

    async def scenario():
        task = asyncio.create_task(
            sup.run(token="run-token-abcdefghijklmnop", install_signals=False)
        )
        for _ in range(250):
            if any(ep == "sync" and body.get("status") == "ready" for ep, body in control.posts):
                break
            await asyncio.sleep(0.02)
        sup.state.begin_drain("sigterm")
        code = await asyncio.wait_for(task, timeout=25.0)
        await loopback.aclose()
        if sup._shared_client is not None:
            await sup._shared_client.aclose()
        return code

    code = asyncio.run(scenario())
    assert code == 0
    assert sup._credential_leases_disabled is True
    cred_posts = [body for ep, body in control.posts if ep == "credentials"]
    assert cred_posts and cred_posts[0] == {
        "active_generation": 4,
        "cloud_session_id": "cloud-sess-1",
    }
    assert not any(t.get_name() == "rc-credential-leases" for t in sup._tasks)


def test_credential_secret_lease_stores_value_logs_nothing_and_revokes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    from local_operator.secrets import access
    from local_operator.secrets.errors import SecretNotFound

    cfg = tmp_path / "cfg"
    sup = _lease_supervisor(tmp_path)
    secret = "lease-secret-value-0123456789"
    lease = {
        "lease_id": "cl_sec_1",
        "key": "secret:MY_LEASE_SECRET",
        "kind": "static",
        "access_token": secret,
        "expires_at": "2027-01-01T00:00:00Z",
        "material_version": 1,
        "scope": "",
        "label": "Secret MY_LEASE_SECRET",
    }
    with caplog.at_level(logging.DEBUG):
        sup._apply_credential_leases({"leases": [lease], "revoked": []})
        assert access.open_store(cfg).get("MY_LEASE_SECRET") == secret.encode("utf-8")
        # Same material_version re-delivery is a no-op (no store rewrite churn).
        sup._apply_credential_leases({"leases": [lease], "revoked": []})
        assert sup._credential_leases["cl_sec_1"]["delivered"] is True
        sup._apply_credential_leases({"leases": [], "revoked": ["cl_sec_1"]})
    assert "cl_sec_1" not in sup._credential_leases
    with pytest.raises(SecretNotFound):
        access.open_store(cfg).get("MY_LEASE_SECRET")
    assert secret not in caplog.text


def test_credential_mcp_lease_writes_mcp_oauth_row_and_drops_on_revoke(tmp_path: Path):
    from local_operator.providers.auth_store import AuthStore

    cfg = tmp_path / "cfg"
    sup = _lease_supervisor(tmp_path)
    url = "https://mcp.example.com/mcp"
    token = "mcp-lease-token-0123456789"
    sup._apply_credential_leases(
        {
            "leases": [
                {
                    "lease_id": "cl_mcp_1",
                    "key": f"mcp:{url}",
                    "kind": "bearer",
                    "access_token": token,
                    "expires_at": "2099-01-01T00:00:00Z",
                    "material_version": 1,
                    "scope": "read",
                }
            ],
            "revoked": [],
        }
    )
    store = AuthStore(db_path=cfg / "auth.db", config_dir=cfg)
    try:
        rows = store.list_credentials("mcp-oauth")
        assert [r.identity_key for r in rows] == [url]
        tokens = rows[0].data["tokens"]
        assert tokens["access_token"] == token
        assert tokens["token_type"] == "Bearer"
        assert tokens["scope"] == "read"
        assert tokens["expires_in"] > 0
    finally:
        store.close()
    sup._apply_credential_leases({"leases": [], "revoked": ["cl_mcp_1"]})
    store = AuthStore(db_path=cfg / "auth.db", config_dir=cfg)
    try:
        assert store.list_credentials("mcp-oauth") == []
    finally:
        store.close()


def test_credential_github_lease_sets_memory_token_and_clears_on_revoke(tmp_path: Path):
    from local_operator.network.credentials import github

    sup = _lease_supervisor(tmp_path)
    try:
        sup._apply_credential_leases(
            {
                "leases": [
                    {
                        "lease_id": "cl_gh_1",
                        "key": "github",
                        "kind": "static",
                        "access_token": "ghs_cloud_lease_token",
                        "material_version": 1,
                    }
                ],
                "revoked": [],
            }
        )
        assert github.leased_github_token() == "ghs_cloud_lease_token"
        env, token = github.borrowed_git_env()
        assert token == "ghs_cloud_lease_token"
        assert env["GH_TOKEN"] == "ghs_cloud_lease_token"
        assert env["GITHUB_TOKEN"] == "ghs_cloud_lease_token"
        sup._apply_credential_leases({"leases": [], "revoked": ["cl_gh_1"]})
        assert github.leased_github_token() == ""
    finally:
        github.set_leased_github_token("")


def test_credential_unknown_key_is_status_only_and_never_raises(tmp_path: Path):
    sup = _lease_supervisor(tmp_path)
    sup._apply_credential_leases(
        {
            "leases": [
                {
                    "lease_id": "cl_unknown",
                    "key": "openai",
                    "kind": "static",
                    "access_token": "sk-whatever",
                    "material_version": 1,
                }
            ],
            "revoked": [],
        }
    )
    record = sup._credential_leases["cl_unknown"]
    assert record["key"] == "openai" and record["delivered"] is False


def test_credential_lease_loop_200_applies_and_401_drops_all_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from local_operator.secrets import access
    from local_operator.secrets.errors import SecretNotFound

    monkeypatch.setattr(runner_mod, "CREDENTIAL_LEASE_REFRESH_INTERVAL_S", 0.05)

    # 200: applies a secret lease and posts the exact body.
    payload = {
        "leases": [
            {
                "lease_id": "cl_loop_1",
                "key": "secret:LOOP_TOKEN",
                "kind": "static",
                "access_token": "loop-secret-value",
                "material_version": 1,
            }
        ],
        "revoked": [],
    }
    control = _PostOnlyControl(200, payload)
    sup = _lease_supervisor(tmp_path / "a", control=cast(RunnerControlClient, control))
    sup.state.active_generation = 7
    sup.state.cloud_session_id = "cloud-sess-7"

    async def one_tick():
        task = asyncio.create_task(sup._credential_lease_loop())
        for _ in range(200):
            if control.posts:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.02)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(one_tick())
    assert control.posts[0] == (
        "credentials",
        {"active_generation": 7, "cloud_session_id": "cloud-sess-7"},
    )
    assert access.open_store(tmp_path / "a" / "cfg").get("LOOP_TOKEN") == b"loop-secret-value"

    # 401: drops every held lease, latches terminal/revoke, and the loop returns.
    control401 = _PostOnlyControl(401)
    sup2 = _lease_supervisor(tmp_path / "b", control=cast(RunnerControlClient, control401))
    sup2.state.active_generation = 7
    sup2.state.cloud_session_id = "cloud-sess-7"
    sup2._apply_credential_leases(payload)
    assert access.open_store(tmp_path / "b" / "cfg").get("LOOP_TOKEN") == b"loop-secret-value"

    async def run_to_stop():
        await asyncio.wait_for(sup2._credential_lease_loop(), timeout=5.0)

    asyncio.run(run_to_stop())
    assert sup2._credential_leases == {}
    assert sup2.state.terminal is True
    with pytest.raises(SecretNotFound):
        access.open_store(tmp_path / "b" / "cfg").get("LOOP_TOKEN")


def test_cleanup_clears_held_credential_leases(tmp_path: Path):
    from local_operator.network.credentials import github
    from local_operator.secrets import access
    from local_operator.secrets.errors import SecretNotFound

    cfg = tmp_path / "cfg"
    sup = _lease_supervisor(tmp_path)
    sup._apply_credential_leases(
        {
            "leases": [
                {
                    "lease_id": "cl_clean_1",
                    "key": "secret:CLEAN_TOKEN",
                    "kind": "static",
                    "access_token": "cleanup-secret-value",
                    "material_version": 1,
                },
                {
                    "lease_id": "cl_clean_gh",
                    "key": "github",
                    "kind": "static",
                    "access_token": "ghs_cleanup_token",
                    "material_version": 1,
                },
            ],
            "revoked": [],
        }
    )
    assert access.open_store(cfg).get("CLEAN_TOKEN") == b"cleanup-secret-value"
    try:
        asyncio.run(sup._cleanup())
        assert sup._credential_leases == {}
        assert github.leased_github_token() == ""
        with pytest.raises(SecretNotFound):
            access.open_store(cfg).get("CLEAN_TOKEN")
    finally:
        github.set_leased_github_token("")


def test_credential_mcp_revoke_purges_token_bytes_and_hardens_modes(tmp_path: Path):
    cfg = tmp_path / "cfg"
    sup = _lease_supervisor(tmp_path)
    url = "https://mcp.example.com/mcp"
    token = "mcp-lease-purge-token-0123456789"
    sup._apply_credential_leases(
        {
            "leases": [
                {
                    "lease_id": "cl_mcp_purge",
                    "key": f"mcp:{url}",
                    "kind": "bearer",
                    "access_token": token,
                    "expires_at": "2099-01-01T00:00:00Z",
                    "material_version": 1,
                }
            ],
            "revoked": [],
        }
    )
    db = cfg / "auth.db"
    assert db.exists()
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o700
    sidecars = [db, Path(str(db) + "-wal"), Path(str(db) + "-shm")]

    def all_db_bytes() -> bytes:
        return b"".join(p.read_bytes() for p in sidecars if p.exists())

    for path in sidecars:
        if path.exists():
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert token.encode() in all_db_bytes()

    sup._apply_credential_leases({"leases": [], "revoked": ["cl_mcp_purge"]})
    assert token.encode() not in all_db_bytes()


def test_credential_lease_loop_drops_locally_expired_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from local_operator.secrets import access
    from local_operator.secrets.errors import SecretNotFound

    monkeypatch.setattr(runner_mod, "CREDENTIAL_LEASE_REFRESH_INTERVAL_S", 0.05)
    control = _PostOnlyControl(200, {"leases": [], "revoked": []})
    sup = _lease_supervisor(tmp_path, control=cast(RunnerControlClient, control))
    sup._apply_credential_leases(
        {
            "leases": [
                {
                    "lease_id": "cl_expired",
                    "key": "secret:EXPIRED_TOKEN",
                    "kind": "static",
                    "access_token": "expired-secret-value",
                    "expires_at": "2000-01-01T00:00:00Z",
                    "material_version": 1,
                }
            ],
            "revoked": [],
        }
    )
    cfg = tmp_path / "cfg"
    assert access.open_store(cfg).get("EXPIRED_TOKEN") == b"expired-secret-value"

    async def one_tick():
        task = asyncio.create_task(sup._credential_lease_loop())
        for _ in range(200):
            if control.posts:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.01)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(one_tick())
    assert "cl_expired" not in sup._credential_leases
    with pytest.raises(SecretNotFound):
        access.open_store(cfg).get("EXPIRED_TOKEN")


def test_credential_lease_loop_404_after_delivery_drops_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from local_operator.secrets import access
    from local_operator.secrets.errors import SecretNotFound

    monkeypatch.setattr(runner_mod, "CREDENTIAL_LEASE_REFRESH_INTERVAL_S", 0.01)
    control = _PostOnlyControl(404)
    sup = _lease_supervisor(tmp_path, control=cast(RunnerControlClient, control))
    sup._apply_credential_leases(
        {
            "leases": [
                {
                    "lease_id": "cl_404",
                    "key": "secret:GONE_TOKEN",
                    "kind": "static",
                    "access_token": "gone-secret-value",
                    "expires_at": "2099-01-01T00:00:00Z",
                    "material_version": 1,
                }
            ],
            "revoked": [],
        }
    )
    asyncio.run(asyncio.wait_for(sup._credential_lease_loop(), timeout=5.0))
    assert sup._credential_leases == {}
    assert sup._credential_leases_disabled is True
    with pytest.raises(SecretNotFound):
        access.open_store(tmp_path / "cfg").get("GONE_TOKEN")


def test_credential_lease_loop_403_drops_all_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from local_operator.network.credentials import github
    from local_operator.secrets import access
    from local_operator.secrets.errors import SecretNotFound

    monkeypatch.setattr(runner_mod, "CREDENTIAL_LEASE_REFRESH_INTERVAL_S", 0.01)
    control = _PostOnlyControl(403)
    sup = _lease_supervisor(tmp_path, control=cast(RunnerControlClient, control))
    try:
        sup._apply_credential_leases(
            {
                "leases": [
                    {
                        "lease_id": "cl_403_sec",
                        "key": "secret:FORBIDDEN_TOKEN",
                        "kind": "static",
                        "access_token": "forbidden-secret-value",
                        "expires_at": "2099-01-01T00:00:00Z",
                        "material_version": 1,
                    },
                    {
                        "lease_id": "cl_403_gh",
                        "key": "github",
                        "kind": "static",
                        "access_token": "ghs_forbidden",
                        "material_version": 1,
                    },
                ],
                "revoked": [],
            }
        )
        assert github.leased_github_token() == "ghs_forbidden"
        asyncio.run(asyncio.wait_for(sup._credential_lease_loop(), timeout=5.0))
        assert sup._credential_leases == {}
        assert sup.state.terminal is True
        assert github.leased_github_token() == ""
        with pytest.raises(SecretNotFound):
            access.open_store(tmp_path / "cfg").get("FORBIDDEN_TOKEN")
    finally:
        github.set_leased_github_token("")


def test_superseding_lease_delivers_first_and_drops_old_only_on_success(tmp_path: Path):
    from local_operator.secrets import access

    sup = _lease_supervisor(tmp_path)
    cfg = tmp_path / "cfg"
    sup._apply_credential_leases(
        {
            "leases": [
                {
                    "lease_id": "cl_old",
                    "key": "secret:SUPERSEDE",
                    "kind": "static",
                    "access_token": "old-secret-value",
                    "expires_at": "2099-01-01T00:00:00Z",
                    "material_version": 1,
                }
            ],
            "revoked": [],
        }
    )
    assert access.open_store(cfg).get("SUPERSEDE") == b"old-secret-value"

    # A failed new delivery leaves the old record and its material intact.
    real_write = sup._write_lease_secret

    def boom(name: str, value: str) -> None:
        raise RuntimeError("store unavailable")

    setattr(sup, "_write_lease_secret", boom)
    sup._apply_credential_leases(
        {
            "leases": [
                {
                    "lease_id": "cl_new_fail",
                    "key": "secret:SUPERSEDE",
                    "kind": "static",
                    "access_token": "new-secret-value",
                    "expires_at": "2099-01-01T00:00:00Z",
                    "material_version": 2,
                }
            ],
            "revoked": [],
        }
    )
    assert "cl_old" in sup._credential_leases
    assert "cl_new_fail" not in sup._credential_leases
    assert access.open_store(cfg).get("SUPERSEDE") == b"old-secret-value"

    # A successful new delivery replaces the material and forgets the old id.
    setattr(sup, "_write_lease_secret", real_write)
    sup._apply_credential_leases(
        {
            "leases": [
                {
                    "lease_id": "cl_new_ok",
                    "key": "secret:SUPERSEDE",
                    "kind": "static",
                    "access_token": "new-secret-value",
                    "expires_at": "2099-01-01T00:00:00Z",
                    "material_version": 3,
                }
            ],
            "revoked": [],
        }
    )
    assert "cl_new_ok" in sup._credential_leases
    assert "cl_old" not in sup._credential_leases
    assert sup._credential_leases["cl_new_ok"]["delivered"] is True
    assert access.open_store(cfg).get("SUPERSEDE") == b"new-secret-value"
