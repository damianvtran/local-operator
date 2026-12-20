"""Tests for FastAPI telemetry opt-out, install health verification, rescue retries, and CLI verbs.

Exercises both pure-Python metadata inspection and REAL subprocess probes
(against the worktree's own ``.venv`` and against broken isolated venvs) so
the pre-promotion gate, bounded rescue retries, and ``lop install
{check,repair,rollback}`` paths are verified end-to-end without touching live
user state.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import venv
import warnings
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from local_operator import cli, install_health, install_transaction
from local_operator import update as update_mod
from local_operator.install_health import (
    InstallHealthReport,
    inspect_site_packages_dependencies,
    looks_like_dependency_failure,
    verify_install_root,
)
from local_operator.server import app as server_app_mod
from local_operator.update import InstallKind, UpdateError


def _write_stub_interpreter(root: Path, script: str) -> Path:
    """Create a POSIX shell stub as the venv's ``bin/python3`` interpreter."""
    py = root / "bin" / "python3"
    py.parent.mkdir(parents=True)
    py.write_text(script, encoding="utf-8")
    py.chmod(0o755)
    return root


def _write_dist_info(
    site_packages: Path,
    name: str,
    version: str,
    requires: tuple[str, ...] = (),
) -> Path:
    dist_name = name.replace("-", "_")
    dist = site_packages / f"{dist_name}-{version}.dist-info"
    dist.mkdir(parents=True, exist_ok=True)
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {name}",
        f"Version: {version}",
    ]
    for req in requires:
        lines.append(f"Requires-Dist: {req}")
    (dist / "METADATA").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dist


def _write_probe_app(root: Path, source: str) -> Path:
    """Install a synthetic app for the real isolated subprocess, without pip."""
    import packaging

    venv.EnvBuilder(symlinks=os.name != "nt", with_pip=False).create(root)
    site = next(root.glob("lib/python*/site-packages"), root / "Lib" / "site-packages")
    (site / "packaging.pth").write_text(
        f"{Path(packaging.__file__).resolve().parent.parent}\n", encoding="utf-8"
    )
    _write_dist_info(site, "local-operator", "0.117.14")
    server = site / "local_operator" / "server"
    server.mkdir(parents=True)
    (server.parent / "__init__.py").touch()
    (server / "__init__.py").touch()
    (server / "app.py").write_text(source, encoding="utf-8")
    return server


def _make_generation(
    name: str,
    version: str = "0.117.14",
    *,
    unfinished: bool = False,
) -> Path:
    generation = update_mod.generations_dir() / name
    venv_root = update_mod._generation_install_root(generation)
    site_packages = (
        venv_root
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    _write_dist_info(site_packages, "local-operator", version)
    bin_dir = generation / update_mod._interpreter_dir()
    bin_dir.mkdir(parents=True, exist_ok=True)
    for script in ("lop", "local-operator"):
        path = bin_dir / script
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(0o755)
    interp = update_mod._venv_interpreter(venv_root)
    interp.parent.mkdir(parents=True, exist_ok=True)
    interp.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    interp.chmod(0o755)
    (venv_root / ".lop-source").write_text(f"pypi {version}\n", encoding="utf-8")
    if unfinished:
        (generation / install_transaction.ATTEMPT_NAME).write_text(
            json.dumps({"pid": os.getpid(), "nonce": "in-flight"}),
            encoding="utf-8",
        )
    return generation


def _healthy_report(root: Path, version: str = "0.117.14") -> InstallHealthReport:
    return InstallHealthReport(
        ok=True,
        install_root=root,
        python=root / "bin" / "python3",
        version=version,
        dependency_issues=(),
        runtime_error="",
        checks=(
            "dependencies: ok",
            f"import local_operator: ok ({version})",
            "server /health: ok (HTTP 200)",
        ),
    )


def _unhealthy_report(
    root: Path,
    *,
    deps: tuple[str, ...] = (
        "local-operator 0.117.14 requires opentelemetry-api>=1.28.0,!=1.46.0, "
        "but 1.46.0 is installed",
    ),
    runtime_error: str = "GET /health returned HTTP 500: TypeError",
    version: str = "0.117.14",
) -> InstallHealthReport:
    return InstallHealthReport(
        ok=False,
        install_root=root,
        python=root / "bin" / "python3",
        version=version,
        dependency_issues=deps,
        runtime_error=runtime_error,
        checks=(
            f"dependencies: {len(deps)} issue(s)" if deps else "dependencies: ok",
            "server /health: failed (HTTP 500)",
        ),
    )


@pytest.fixture
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / ".local-operator"))
    monkeypatch.delenv("LOP_INSTALL_ROOT", raising=False)
    monkeypatch.setattr(update_mod, "_fresh_publication", lambda _target, _mode: None)
    monkeypatch.setattr(update_mod, "_verify_signed_candidate", lambda _gen, _mode: None)
    return tmp_path


class TestFastApiTelemetryGuard:
    def test_disables_telemetry_by_default_when_supported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("FASTAPI_OTEL_AUTO_CONFIGURE", raising=False)
        kwargs = server_app_mod._default_fastapi_telemetry_kwargs()
        assert kwargs == {
            "telemetry": {
                "tracing": False,
                "metrics": False,
                "logs": False,
                "auto_configure": False,
            }
        }

    @pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", " Yes "])
    def test_respects_opt_in_env_var(self, monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
        monkeypatch.setenv("FASTAPI_OTEL_AUTO_CONFIGURE", raw)
        assert server_app_mod._default_fastapi_telemetry_kwargs() == {}

    def test_omits_kwarg_for_older_fastapi_without_telemetry_param(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("FASTAPI_OTEL_AUTO_CONFIGURE", raising=False)

        class LegacyFastAPI:
            def __init__(self, *, title: str = "") -> None:
                self.title = title

        assert (
            server_app_mod._default_fastapi_telemetry_kwargs(
                fastapi_cls=LegacyFastAPI  # type: ignore[arg-type]
            )
            == {}
        )

    def test_real_server_app_health_returns_200(self) -> None:
        async def probe() -> tuple[int | None, str]:
            status: int | None = None
            chunks: list[bytes] = []

            async def receive() -> dict[str, object]:
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(msg: Any) -> None:
                nonlocal status
                if msg["type"] == "http.response.start":
                    raw = msg.get("status")
                    if isinstance(raw, int):
                        status = raw
                elif msg["type"] == "http.response.body":
                    chunk = msg.get("body")
                    if isinstance(chunk, (bytes, bytearray)):
                        chunks.append(bytes(chunk))

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/health",
                "raw_path": b"/health",
                "query_string": b"",
                "headers": [(b"host", b"127.0.0.1")],
                "client": ("127.0.0.1", 0),
                "server": ("127.0.0.1", 80),
            }
            await server_app_mod.app(scope, receive, send)
            return status, b"".join(chunks).decode("utf-8", "replace")

        status, body = asyncio.run(probe())
        assert status == 200, body
        payload = json.loads(body)
        assert payload["status"] == 200


class TestDependencyMetadataInspection:
    def test_healthy_tree_reports_no_issues(self, tmp_path: Path) -> None:
        site = tmp_path / "site-packages"
        _write_dist_info(
            site,
            "local-operator",
            "0.117.14",
            requires=(
                "opentelemetry-api>=1.28.0,!=1.46.0",
                "pytest>=8.0; extra == 'dev'",
            ),
        )
        _write_dist_info(site, "opentelemetry-api", "1.46.1")
        assert inspect_site_packages_dependencies(site) == ()

    def test_detects_missing_and_conflicting_distributions(self, tmp_path: Path) -> None:
        site = tmp_path / "site-packages"
        _write_dist_info(
            site,
            "local-operator",
            "0.117.14",
            requires=(
                "opentelemetry-api>=1.28.0,!=1.46.0",
                "missing-pkg>=2.0",
                "only-for-extra>=1.0; extra == 'test'",
                "unparseable ;;; !!!",
            ),
        )
        _write_dist_info(site, "opentelemetry-api", "1.46.0")
        issues = inspect_site_packages_dependencies(site)
        assert any(
            "opentelemetry-api" in i
            and ">=1.28.0" in i
            and "!=1.46.0" in i
            and "but 1.46.0 is installed" in i
            for i in issues
        ), issues
        assert any("missing-pkg>=2.0" in i and "not installed" in i for i in issues)
        assert not any("only-for-extra" in i for i in issues)

    def test_detects_duplicate_dist_info_metadata(self, tmp_path: Path) -> None:
        site = tmp_path / "site-packages"
        _write_dist_info(site, "opentelemetry-api", "1.46.0")
        _write_dist_info(site, "opentelemetry-api", "1.46.1")
        _write_dist_info(site, "My_Pkg", "1.0.0")
        _write_dist_info(site, "my-pkg", "2.0.0")

        issues = inspect_site_packages_dependencies(site)
        assert any(
            "duplicate metadata for opentelemetry-api" in i and "1.46.0" in i and "1.46.1" in i
            for i in issues
        ), issues
        assert any(
            "duplicate metadata" in i and "1.0.0" in i and "2.0.0" in i for i in issues
        ), issues

    def test_looks_like_dependency_failure(self) -> None:
        assert looks_like_dependency_failure("error: ResolutionImpossible: unsatisfiable")
        assert looks_like_dependency_failure(
            "TypeError: get_logger() takes 1 positional argument but 2 were given"
        )
        assert looks_like_dependency_failure("ImportError: cannot import name ProxyLoggerProvider")
        assert looks_like_dependency_failure("GET /health returned HTTP 500")
        assert not looks_like_dependency_failure("everything installed cleanly")
        assert not looks_like_dependency_failure("")


class TestVerifyInstallRootSubprocess:
    def test_passes_against_worktree_venv(self) -> None:
        report = verify_install_root(Path(sys.prefix))
        assert report.ok, report.detail_lines()
        assert report.version != ""
        assert report.dependency_issues == ()
        assert report.runtime_error == ""
        assert any("server /health: ok (HTTP 200)" in item for item in report.checks)

    def test_detects_broken_isolated_venv_with_dep_conflict_and_http_500(
        self, tmp_path: Path
    ) -> None:
        broken_venv = tmp_path / "broken-venv"
        venv.EnvBuilder(symlinks=True, with_pip=False).create(broken_venv)
        # Locate the venv's site-packages directory.
        site_candidates = list(broken_venv.glob("lib/python*/site-packages"))
        if not site_candidates:
            site_candidates = [broken_venv / "Lib" / "site-packages"]
        site = site_candidates[0]
        site.mkdir(parents=True, exist_ok=True)
        # Copy packaging into the isolated venv via .pth so metadata checks run.
        import packaging

        packaging_parent = str(Path(packaging.__file__).resolve().parent.parent)
        (site / "test_packaging.pth").write_text(f"{packaging_parent}\n", encoding="utf-8")
        # Plant a conflicting dependency pair AND a stub local_operator whose /health returns 500.
        _write_dist_info(
            site,
            "local-operator",
            "0.117.14",
            requires=("opentelemetry-api>=1.28.0,!=1.46.0",),
        )
        _write_dist_info(site, "opentelemetry-api", "1.46.0")
        pkg = site / "local_operator" / "server"
        pkg.mkdir(parents=True)
        (site / "local_operator" / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "app.py").write_text(
            "async def app(scope, receive, send):\n"
            "    await send({'type': 'http.response.start', 'status': 500, 'headers': []})\n"
            "    await send({'type': 'http.response.body', 'body': b'TypeError: get_logger'})\n",
            encoding="utf-8",
        )

        report = verify_install_root(broken_venv, timeout_s=20.0)
        assert not report.ok
        assert any("opentelemetry-api" in i and "1.46.0" in i for i in report.dependency_issues)
        assert "HTTP 500" in report.runtime_error

    def test_reports_missing_interpreter(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty-root"
        empty.mkdir()
        report = verify_install_root(empty)
        assert not report.ok
        assert report.python is None
        assert "no Python interpreter" in report.runtime_error

    def test_probe_detects_duplicate_dist_info_in_isolated_venv(self, tmp_path: Path) -> None:
        dup_venv = tmp_path / "dup-venv"
        venv.EnvBuilder(symlinks=True, with_pip=False).create(dup_venv)
        site_candidates = list(dup_venv.glob("lib/python*/site-packages"))
        if not site_candidates:
            site_candidates = [dup_venv / "Lib" / "site-packages"]
        site = site_candidates[0]
        site.mkdir(parents=True, exist_ok=True)
        import packaging

        packaging_parent = str(Path(packaging.__file__).resolve().parent.parent)
        (site / "test_packaging.pth").write_text(f"{packaging_parent}\n", encoding="utf-8")
        _write_dist_info(site, "local-operator", "0.117.14")
        _write_dist_info(site, "opentelemetry-api", "1.46.0")
        _write_dist_info(site, "opentelemetry-api", "1.46.1")
        pkg = site / "local_operator"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")

        report = verify_install_root(dup_venv, check_server=False, timeout_s=20.0)
        assert not report.ok
        assert any(
            "duplicate metadata for opentelemetry-api" in i and "1.46.0" in i and "1.46.1" in i
            for i in report.dependency_issues
        ), report.dependency_issues

    def test_probe_respects_include_system_site_packages_in_pyvenv_cfg(
        self, tmp_path: Path
    ) -> None:
        iso_venv = tmp_path / "iso-venv"
        sys_venv = tmp_path / "sys-venv"
        venv.EnvBuilder(symlinks=True, with_pip=False, system_site_packages=False).create(iso_venv)
        venv.EnvBuilder(symlinks=True, with_pip=False, system_site_packages=True).create(sys_venv)

        # Extract the probe's _includes_system_site_packages / _target_site_dirs
        # definitions and run them directly inside each real venv interpreter so
        # sys.prefix, sys.base_prefix, sys.path, and pyvenv.cfg are all real.
        helper_src = install_health._PROBE_SCRIPT.split("def _check_dependencies", 1)[0]
        check_code = (
            helper_src
            + "\nimport json as _json\n"
            + "print(_json.dumps({'inc': _includes_system_site_packages(), "
            + "'dirs': _target_site_dirs(), 'base': str(Path(sys.base_prefix).resolve())}))\n"
        )

        def run_probe_dirs(venv_root: Path) -> dict[str, Any]:
            py = install_health._locate_venv_python(venv_root)
            assert py is not None
            proc = subprocess.run(
                [str(py), "-B", "-P", "-c", check_code],
                capture_output=True,
                text=True,
                check=True,
            )
            return json.loads(proc.stdout.strip().splitlines()[-1])

        iso_out = run_probe_dirs(iso_venv)
        sys_out = run_probe_dirs(sys_venv)

        assert iso_out["inc"] is False
        assert sys_out["inc"] is True
        base_prefix = Path(sys_out["base"])
        # Isolated venv keeps ONLY its own prefix site-packages.
        assert all(Path(d).is_relative_to(iso_venv.resolve()) for d in iso_out["dirs"]), iso_out[
            "dirs"
        ]
        # System-site-packages venv also retains base_prefix site-packages.
        assert any(Path(d).is_relative_to(base_prefix) for d in sys_out["dirs"]), sys_out["dirs"]

    @pytest.mark.skipif(os.name == "nt", reason="POSIX shell stub interpreter")
    def test_probe_timeout_closes_pipes_with_zero_resource_warnings(self, tmp_path: Path) -> None:
        slow_root = tmp_path / "slow-venv"
        py = slow_root / "bin" / "python3"
        py.parent.mkdir(parents=True)
        py.write_text("#!/bin/sh\nsleep 30\n", encoding="utf-8")
        py.chmod(0o755)

        # Drain cyclic garbage left by earlier tests in this xdist worker (e.g.
        # CPython 3.13 ``sqlite3.Connection`` ``ResourceWarning``s from bare
        # ``with sqlite3.connect(...)`` helpers; witness job 146081461304) so
        # only warnings raised during ``verify_install_root`` are asserted.
        # Suppressing during the pre-drain also keeps pytest's warning recorder
        # from holding ``WarningMessage.source`` references to those objects.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ResourceWarning)
            gc.collect()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            report = verify_install_root(slow_root, timeout_s=0.1)
            gc.collect()

        assert not report.ok
        assert "timed out" in report.runtime_error
        resource_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
        assert resource_warnings == [], [str(w.message) for w in resource_warnings]

    def test_app_import_progress_keeps_verification_alive_past_stall_window(
        self, tmp_path: Path
    ) -> None:
        # Model a slow import graph, not just a stub printing progress. Space
        # out fresh imports so the stage exceeds the stall window on its own.
        root = tmp_path / "healthy-venv"
        server = _write_probe_app(
            root,
            "import time\n"
            "for i in range(10):\n"
            "    time.sleep(0.9)\n"
            "    __import__(f'local_operator.server.part{i}')\n"
            "async def app(scope, receive, send):\n"
            "    assert scope['method'] == 'GET' and scope['path'] == '/health'\n"
            "    await send({'type': 'http.response.start', 'status': 200})\n"
            "    await send({'type': 'http.response.body', 'body': b'ok'})\n",
        )
        for i in range(10):
            (server / f"part{i}.py").touch()
        report = verify_install_root(root, timeout_s=8.0)
        assert report.ok, report.detail_lines()
        assert report.version == "0.117.14"
        assert report.dependency_issues == ()
        assert report.runtime_error == ""
        assert report.checks[-1] == "server /health: ok (HTTP 200)"

    @pytest.mark.skipif(os.name == "nt", reason="POSIX shell stub interpreter")
    def test_inherited_output_handles_do_not_delay_probe_exit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Keep a bounded helper holding both outputs past leader exit. Defer
        # group cleanup to simulate a descendant outside the reaper's reach,
        # without actually detaching anything from our own group.
        expired = tmp_path / "expired"
        root = _write_stub_interpreter(
            tmp_path / "inherited-venv",
            "#!/bin/sh\n"
            f"(sleep 10; touch {shlex.quote(str(expired))}) &\n"
            "echo '__LOP_INSTALL_HEALTH_JSON__:{\"ok\":true}'\n",
        )
        reap = install_health._reap_process_group
        groups: list[subprocess.Popen[bytes]] = []
        monkeypatch.setattr(install_health, "_reap_process_group", groups.append)
        try:
            report = verify_install_root(root)
            assert report.ok, report.detail_lines()
            assert not expired.exists(), "waited for EOF from the inherited handles"
        finally:
            for process in groups:
                reap(process)

    @pytest.mark.skipif(os.name == "nt", reason="POSIX shell stub interpreter")
    def test_probe_that_stalls_after_progress_times_out_by_stall_window(
        self, tmp_path: Path
    ) -> None:
        root = _write_stub_interpreter(
            tmp_path / "stall-venv",
            "#!/bin/sh\n" 'printf . >> "$LOP_HEALTH_PROGRESS"\n' "sleep 30\n",
        )
        started = time.monotonic()
        report = verify_install_root(root, timeout_s=0.4)
        elapsed = time.monotonic() - started
        assert not report.ok
        assert "timed out" in report.runtime_error
        assert "without progress" in report.runtime_error
        assert report.checks == ("probe: timed out (0.4s without progress)",)
        assert elapsed < 10.0, elapsed

    @pytest.mark.skipif(os.name == "nt", reason="POSIX shell stub interpreter")
    def test_probe_reporting_progress_forever_times_out_at_ceiling(self, tmp_path: Path) -> None:
        root = _write_stub_interpreter(
            tmp_path / "forever-venv",
            "#!/bin/sh\n"
            "while true; do\n"
            '  printf . >> "$LOP_HEALTH_PROGRESS"\n'
            "  sleep 0.05\n"
            "done\n",
        )
        started = time.monotonic()
        report = verify_install_root(root, timeout_s=1.0, ceiling_s=0.6)
        elapsed = time.monotonic() - started
        assert not report.ok
        assert "timed out" in report.runtime_error
        assert "absolute ceiling" in report.runtime_error
        assert report.checks == ("probe: timed out (0.6s ceiling)",)
        assert elapsed < 10.0, elapsed


class TestGenerationPrePromotionAndRescueRetry:
    def test_unpatched_verify_blocks_promotion_of_broken_generation(
        self, isolated_home: Path
    ) -> None:
        # First plant a valid existing current generation so we prove it stays untouched.
        good = _make_generation("20261204T000001Z-good", "0.117.13")
        update_mod.flip_pointer(good)

        def build_broken_tree(argv: list[str], env: dict[str, str]) -> int:
            venv_root = Path(env["UV_TOOL_DIR"]) / "local-operator"
            site = (
                venv_root
                / "lib"
                / f"python{sys.version_info.major}.{sys.version_info.minor}"
                / "site-packages"
            )
            _write_dist_info(site, "local-operator", "0.117.14")
            return 0

        # _verify_candidate_runtime is UNPATCHED here: build_broken_tree writes
        # no Python interpreter, so real verification MUST block promotion.
        with pytest.raises(UpdateError) as exc_info:
            update_mod.install_into_generation(runner=build_broken_tree, version="0.117.14")

        msg = str(exc_info.value)
        assert "candidate runtime verification failed" in msg
        assert "lop install repair" in msg
        assert update_mod.current_generation() == good.resolve()
        assert [p.name for p in update_mod.generations_dir().iterdir()] == [good.name]

    @pytest.mark.parametrize(
        ("body", "failure"),
        [
            ("import os; os._exit(17)", "health probe exited 17"),
            ("import time; time.sleep(60)", "8s without progress"),
        ],
    )
    def test_crashed_or_stalled_app_never_replaces_current(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch, body: str, failure: str
    ) -> None:
        good = _make_generation("20261204T000001Z-good", "0.117.13")
        update_mod.flip_pointer(good)
        started = isolated_home / "started"

        def build(argv: list[str], env: dict[str, str]) -> int:
            assert update_mod.current_generation() == good.resolve()
            _write_probe_app(
                Path(env["UV_TOOL_DIR"]) / "local-operator",
                f"with open({str(started)!r}, 'a') as f: f.write('.')\n" + body,
            )
            return 0

        # Scale only the bounds. An unconditional 2 s heartbeat would mask the
        # stalled app and force both attempts to hit the ceiling instead.
        monkeypatch.setattr(
            install_health,
            "verify_install_root",
            partial(verify_install_root, timeout_s=8, ceiling_s=24),
        )
        with pytest.raises(UpdateError, match="candidate runtime verification failed") as exc:
            update_mod.install_into_generation(runner=build, version="0.117.14")
        assert failure in str(exc.value)
        assert started.read_text() == ".."
        assert update_mod.current_generation() == good.resolve()
        assert list(update_mod.generations_dir().iterdir()) == [good]

    def test_retries_once_with_rescue_flags_after_exit_failure(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(update_mod, "_verify_candidate_runtime", lambda _g: None)
        calls: list[list[str]] = []
        attempt_files_seen: list[bool] = []

        def flaky_runner(argv: list[str], env: dict[str, str]) -> int:
            calls.append(list(argv))
            gen = Path(env["UV_TOOL_DIR"]).parent
            attempt_files_seen.append((gen / install_transaction.ATTEMPT_NAME).exists())
            if len(calls) == 1:
                # Plant partial debris inside tools/ to confirm attempt 2 wipes it cleanly.
                debris = Path(env["UV_TOOL_DIR"]) / "stale-file"
                debris.parent.mkdir(parents=True, exist_ok=True)
                debris.write_text("stale", encoding="utf-8")
                return 1
            assert not (Path(env["UV_TOOL_DIR"]) / "stale-file").exists()
            venv_root = Path(env["UV_TOOL_DIR"]) / "local-operator"
            site = (
                venv_root
                / "lib"
                / f"python{sys.version_info.major}.{sys.version_info.minor}"
                / "site-packages"
            )
            _write_dist_info(site, "local-operator", "0.117.14")
            return 0

        promoted = update_mod.install_into_generation(runner=flaky_runner, version="0.117.14")
        assert len(calls) == 2
        assert "--reinstall" not in calls[0]
        assert "--reinstall" in calls[1]
        assert "--refresh" in calls[1]
        assert "--no-cache" in calls[1]
        assert attempt_files_seen == [True, True]
        assert update_mod.current_generation() == promoted.resolve()

    def test_retries_once_when_runtime_verification_fails_on_attempt_1(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[list[str]] = []
        verify_attempts = 0

        def fake_verify(_gen: Path) -> None:
            nonlocal verify_attempts
            verify_attempts += 1
            if verify_attempts == 1:
                raise UpdateError("candidate runtime verification failed (HTTP 500)")

        monkeypatch.setattr(update_mod, "_verify_candidate_runtime", fake_verify)

        def runner(argv: list[str], env: dict[str, str]) -> int:
            calls.append(list(argv))
            venv_root = Path(env["UV_TOOL_DIR"]) / "local-operator"
            site = (
                venv_root
                / "lib"
                / f"python{sys.version_info.major}.{sys.version_info.minor}"
                / "site-packages"
            )
            _write_dist_info(site, "local-operator", "0.117.14")
            return 0

        promoted = update_mod.install_into_generation(runner=runner, version="0.117.14")
        assert len(calls) == 2
        assert verify_attempts == 2
        assert "--reinstall" in calls[1] and "--no-cache" in calls[1]
        assert update_mod.current_generation() == promoted.resolve()

    def test_both_attempts_failing_discards_candidate_and_preserves_current(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        good = _make_generation("20261204T000001Z-good", "0.117.13")
        update_mod.flip_pointer(good)
        calls: list[list[str]] = []

        def always_fail(argv: list[str], _env: dict[str, str]) -> int:
            calls.append(list(argv))
            return 2

        with pytest.raises(UpdateError) as exc_info:
            update_mod.install_into_generation(runner=always_fail, version="0.117.14")
        assert len(calls) == 2
        assert "exited 2" in str(exc_info.value)
        assert "lop install repair" in str(exc_info.value)
        assert update_mod.current_generation() == good.resolve()
        assert [p.name for p in update_mod.generations_dir().iterdir()] == [good.name]

    def test_install_into_generation_captures_late_error_past_64kib_and_prints_stderr(
        self,
        isolated_home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # Emit > 64 KiB of leading chatter followed by a dependency conflict at
        # the tail to prove run_installer reads the tail 64 KiB and
        # install_into_generation prints captured failure diagnostics to stderr.
        noisy_fail = [
            sys.executable,
            "-c",
            (
                "import sys; "
                "sys.stdout.write(('Downloading wheel chunk...\\n') * 3000); "
                "sys.stderr.write("
                "'error: ResolutionImpossible: opentelemetry-api 1.46.0 is unsatisfiable\\n'"
                "); "
                "sys.exit(1)"
            ),
        ]
        monkeypatch.setattr(update_mod, "_generation_uv_argv", lambda **_kw: list(noisy_fail))

        with pytest.raises(UpdateError) as exc_info:
            update_mod.install_into_generation(version="0.117.14")

        msg = str(exc_info.value)
        assert "(dependency conflict)" in msg, msg
        assert "ResolutionImpossible" in msg, msg
        err = capsys.readouterr().err
        assert "opentelemetry-api 1.46.0 is unsatisfiable" in err, err


class TestRescueInvocationsAndInPlaceUpgrade:
    def test_rescue_installer_invocation_shapes(self) -> None:
        uv_argv, uv_img = update_mod.rescue_installer_invocation(
            InstallKind.UV_TOOL, version="0.117.14"
        )
        assert uv_img is None
        assert uv_argv == [
            "uv",
            "tool",
            "install",
            "--force",
            "--reinstall",
            "--refresh",
            "--no-cache",
            "local-operator==0.117.14",
        ]

        pip_eager, _ = update_mod.rescue_installer_invocation(InstallKind.PIP)
        assert "--upgrade-strategy" in pip_eager and "eager" in pip_eager
        assert "--no-cache-dir" in pip_eager
        assert "--force-reinstall" not in pip_eager

        pip_force, _ = update_mod.rescue_installer_invocation(InstallKind.PIP, force_reinstall=True)
        assert "--force-reinstall" in pip_force and "--no-cache-dir" in pip_force

        pipx_argv, pipx_img = update_mod.rescue_installer_invocation(InstallKind.PIPX)
        assert pipx_argv == ["pipx", "reinstall", "local-operator"]
        assert pipx_img is None

        with pytest.raises(UpdateError):
            update_mod.rescue_installer_invocation(InstallKind.EDITABLE)

    def test_pip_in_place_upgrade_falls_back_to_eager_then_force_reinstall(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[list[str]] = []

        def fake_installer(argv: list[str], *, executable: str | None = None) -> int:
            seen.append(list(argv))
            return 0

        verifies = 0

        def fake_verify(root: Path) -> InstallHealthReport:
            nonlocal verifies
            verifies += 1
            if verifies < 3:
                return _unhealthy_report(root)
            return _healthy_report(root, version="0.117.14")

        monkeypatch.setattr(update_mod, "_run_installer", fake_installer)
        monkeypatch.setattr(update_mod, "_verify_in_place_install", fake_verify)

        out = update_mod.perform_upgrade(
            target="0.117.14",
            kind=InstallKind.PIP,
            prefix=isolated_home / "venv",
            executable=sys.executable,
        )
        assert out == "0.117.14"
        assert len(seen) == 3
        assert "-U" in seen[0]
        assert "--upgrade-strategy" in seen[1] and "eager" in seen[1]
        assert "--force-reinstall" in seen[2] and "--no-cache-dir" in seen[2]

    def test_pip_in_place_upgrade_raises_loudly_when_all_rescues_stay_unhealthy(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(update_mod, "_run_installer", lambda argv, executable=None: 0)
        monkeypatch.setattr(
            update_mod,
            "_verify_in_place_install",
            lambda root: _unhealthy_report(root),
        )
        with pytest.raises(UpdateError) as exc_info:
            update_mod.perform_upgrade(
                target="0.117.14",
                kind=InstallKind.PIP,
                prefix=isolated_home / "venv",
                executable=sys.executable,
            )
        assert "opentelemetry-api" in str(exc_info.value)
        assert "lop install repair" in str(exc_info.value)


class TestInstallCheckRepairRollbackCommands:
    def test_install_check_healthy_and_unhealthy(
        self,
        isolated_home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        gen = _make_generation("20261204T000001Z-good", "0.117.14")
        update_mod.flip_pointer(gen)
        root = update_mod._generation_install_root(gen)
        monkeypatch.setattr(sys, "prefix", str(root))

        seen_roots: list[Path] = []
        monkeypatch.setattr(
            install_health,
            "verify_install_root",
            lambda r: seen_roots.append(r) or _healthy_report(r),
        )
        assert update_mod.install_check_command() == 0
        assert seen_roots == [root.resolve()] or seen_roots == [root]
        out = capsys.readouterr().out
        assert "healthy" in out
        assert "0.117.14" in out
        assert "ok (HTTP 200)" in out

        monkeypatch.setattr(install_health, "verify_install_root", lambda r: _unhealthy_report(r))
        assert update_mod.install_check_command() == 1
        out = capsys.readouterr().out
        assert "unhealthy" in out
        assert "opentelemetry-api" in out
        assert "lop install repair" in out and "lop install rollback" in out

    def test_install_check_non_generation_venv_ignores_unrelated_current_pointer(
        self,
        isolated_home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # Plant a separate healthy generation AND pointer on disk.
        gen = _make_generation("20261204T000001Z-other", "0.117.14")
        update_mod.flip_pointer(gen)

        for non_gen_root in (
            isolated_home / "pip-venv",
            isolated_home / ".local" / "share" / "uv" / "tools" / "local-operator",
        ):
            non_gen_root.mkdir(parents=True, exist_ok=True)
            monkeypatch.setattr(sys, "prefix", str(non_gen_root))
            checked: list[Path] = []
            monkeypatch.setattr(
                install_health,
                "verify_install_root",
                lambda r: checked.append(r) or _unhealthy_report(r),
            )
            assert update_mod.install_check_command() == 1
            assert checked == [non_gen_root]
            out = capsys.readouterr().out
            assert "lop install repair" in out
            assert "lop install rollback" not in out

        # Even if ~/.local/share/lop/current is a DANGLING symlink, a
        # non-generation pip/uv-tool venv still checks its own sys.prefix.
        pointer = update_mod.pointer_path()
        pointer.unlink()
        pointer.symlink_to(update_mod.generations_dir() / "deleted-generation")
        pip_venv = isolated_home / "pip-venv"
        monkeypatch.setattr(sys, "prefix", str(pip_venv))
        target, problem = update_mod._target_install_root_for_check()
        assert target == pip_venv and problem is None

        # Whereas a process running INSIDE the generation layout DOES report the
        # dangling current pointer.
        monkeypatch.setattr(sys, "prefix", str(update_mod._generation_install_root(gen)))
        target, problem = update_mod._target_install_root_for_check()
        assert target is None and problem is not None and "dangling" in problem
        assert update_mod.install_check_command() == 1
        assert "dangling" in capsys.readouterr().out

        # Explicit LOP_INSTALL_ROOT test seam still wins.
        override = isolated_home / "explicit-override"
        monkeypatch.setenv("LOP_INSTALL_ROOT", str(override))
        assert update_mod._target_install_root_for_check() == (override, None)

    def test_install_repair_non_generation_pip_repairs_sys_prefix_despite_healthy_current(
        self,
        isolated_home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # Unrelated healthy generation exists at ~/.local/share/lop/current.
        healthy_gen = _make_generation("20261204T000001Z-healthy", "0.117.14")
        update_mod.flip_pointer(healthy_gen)
        healthy_gen_root = update_mod._generation_install_root(healthy_gen).resolve()

        pip_venv = isolated_home / "broken-pip-venv"
        pip_venv.mkdir()
        monkeypatch.setattr(sys, "prefix", str(pip_venv))
        monkeypatch.setattr(update_mod, "install_kind", lambda: InstallKind.PIP)

        checked_roots: list[Path] = []
        installer_calls: list[list[str]] = []
        repaired = False

        def fake_verify(root: Path) -> InstallHealthReport:
            checked_roots.append(root)
            if root.resolve() == healthy_gen_root:
                return _healthy_report(root, version="0.117.14")
            if repaired:
                return _healthy_report(root, version="0.117.14")
            return _unhealthy_report(root)

        def fake_installer(argv: list[str], *, executable: str | None = None) -> int:
            nonlocal repaired
            installer_calls.append(list(argv))
            repaired = True
            return 0

        monkeypatch.setattr(install_health, "verify_install_root", fake_verify)
        monkeypatch.setattr(update_mod, "_verify_in_place_install", fake_verify)
        monkeypatch.setattr(update_mod, "_run_installer", fake_installer)

        assert update_mod.install_repair_command(force=False, services=False) == 0
        assert (
            installer_calls
        ), "broken pip venv must not short-circuit on unrelated healthy current"
        assert all(r == pip_venv for r in checked_roots), checked_roots
        assert "repaired" in capsys.readouterr().out

    def test_install_repair_noop_when_healthy_unless_forced(
        self,
        isolated_home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        gen = _make_generation("20261204T000001Z-good", "0.117.14")
        update_mod.flip_pointer(gen)
        root = update_mod._generation_install_root(gen)
        monkeypatch.setattr(sys, "prefix", str(root))

        monkeypatch.setattr(update_mod, "install_kind", lambda: InstallKind.UV_TOOL)
        monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: True)
        monkeypatch.setattr(install_health, "verify_install_root", lambda _r: _healthy_report(root))

        called: list[dict[str, Any]] = []
        monkeypatch.setattr(
            update_mod,
            "install_into_generation",
            lambda *a, **kw: called.append(kw) or gen,
        )

        assert update_mod.install_repair_command(force=False, services=False) == 0
        assert called == []
        assert "healthy" in capsys.readouterr().out

        monkeypatch.setattr(update_mod, "_fetch_pypi_version", lambda: "0.117.14")
        assert update_mod.install_repair_command(force=True, services=False) == 0
        assert len(called) == 1 and called[0]["fresh"] is True

    def test_install_repair_rebuilds_fresh_generation_when_broken(
        self,
        isolated_home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        broken = _make_generation("20261204T000001Z-bad", "0.117.14")
        rebuilt = _make_generation("20261204T000002Z-fresh", "0.117.15")
        update_mod.flip_pointer(broken)
        monkeypatch.setattr(sys, "prefix", str(update_mod._generation_install_root(broken)))

        monkeypatch.setattr(update_mod, "install_kind", lambda: InstallKind.UV_TOOL)
        monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: True)
        monkeypatch.setattr(update_mod, "_fetch_pypi_version", lambda: "0.117.15")
        monkeypatch.setattr(
            install_health,
            "verify_install_root",
            lambda r: _unhealthy_report(r),
        )

        def fake_install(*args: Any, **kwargs: Any) -> Path:
            assert kwargs["fresh"] is True
            assert kwargs["version"] == "0.117.15"
            update_mod.flip_pointer(rebuilt)
            return rebuilt

        monkeypatch.setattr(update_mod, "install_into_generation", fake_install)

        assert update_mod.install_repair_command(force=False, services=False) == 0
        assert update_mod.current_generation() == rebuilt.resolve()
        out = capsys.readouterr().out
        assert "repaired" in out and rebuilt.name in out

    def test_install_repair_falls_back_to_healthy_rollback_when_rebuild_fails(
        self,
        isolated_home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        healthy_prev = _make_generation("20261204T000001Z-good", "0.117.13")
        broken_cur = _make_generation("20261204T000002Z-bad", "0.117.14")
        update_mod.flip_pointer(broken_cur)
        monkeypatch.setattr(sys, "prefix", str(update_mod._generation_install_root(broken_cur)))

        monkeypatch.setattr(update_mod, "install_kind", lambda: InstallKind.UV_TOOL)
        monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: True)
        monkeypatch.setattr(update_mod, "_fetch_pypi_version", lambda: None)

        def fake_verify(root: Path) -> InstallHealthReport:
            if healthy_prev.name in str(root):
                return _healthy_report(root, version="0.117.13")
            return _unhealthy_report(root)

        monkeypatch.setattr(install_health, "verify_install_root", fake_verify)
        monkeypatch.setattr(
            update_mod,
            "install_into_generation",
            lambda *a, **kw: (_ for _ in ()).throw(UpdateError("offline: PyPI unreachable")),
        )

        assert update_mod.install_repair_command(force=False, services=False) == 0
        assert update_mod.current_generation() == healthy_prev.resolve()
        captured = capsys.readouterr()
        assert "offline: PyPI unreachable" in captured.err
        assert "rolled back" in captured.out
        assert healthy_prev.name in captured.out

    def test_install_repair_refuses_editable_with_dev_guidance(
        self,
        isolated_home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(update_mod, "install_kind", lambda: InstallKind.EDITABLE)
        assert update_mod.install_repair_command(force=True, services=False) == 1
        err = capsys.readouterr().err
        assert ".venv" in err and "editable" in err

    def test_install_repair_in_place_pip_uses_eager_then_force_reinstall(
        self,
        isolated_home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(update_mod, "install_kind", lambda: InstallKind.PIP)
        seen: list[list[str]] = []

        def fake_installer(argv: list[str], *, executable: str | None = None) -> int:
            seen.append(list(argv))
            return 0

        calls = 0

        def fake_verify(root: Path) -> InstallHealthReport:
            nonlocal calls
            calls += 1
            # 1: initial health check (unhealthy)
            # 2: after eager upgrade (still unhealthy)
            # 3: after --force-reinstall (healthy!)
            if calls < 3:
                return _unhealthy_report(root)
            return _healthy_report(root, version="0.117.14")

        monkeypatch.setattr(update_mod, "_run_installer", fake_installer)
        monkeypatch.setattr(install_health, "verify_install_root", fake_verify)
        monkeypatch.setattr(update_mod, "_verify_in_place_install", fake_verify)

        assert update_mod.install_repair_command(force=False, services=False) == 0
        assert len(seen) == 2
        assert "--upgrade-strategy" in seen[0] and "eager" in seen[0]
        assert "--force-reinstall" in seen[1]
        assert "repaired" in capsys.readouterr().out

    def test_install_repair_in_place_enforces_admission_and_attests_and_withdraws(
        self,
        isolated_home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        pip_venv = isolated_home / "pip-venv"
        pip_venv.mkdir()
        monkeypatch.setattr(sys, "prefix", str(pip_venv))
        monkeypatch.setattr(update_mod, "install_kind", lambda: InstallKind.PIP)

        # 1. Busy fleet refused by _admit_install() BEFORE attesting or running installer.
        attested_calls: list[dict[str, Any]] = []
        withdrawn_calls: list[dict[str, Any]] = []
        installer_calls: list[list[str]] = []

        monkeypatch.setattr(
            update_mod,
            "_admit_install",
            lambda: (_ for _ in ()).throw(
                UpdateError("sessions are busy at /tmp/cfg; wait until idle and retry")
            ),
        )
        monkeypatch.setattr(
            update_mod,
            "note_doomed_runtimes",
            lambda root, **kw: attested_calls.append({"root": root, **kw}) or [("rec", root)],
        )
        monkeypatch.setattr(
            update_mod,
            "withdraw_involuntary_stops",
            lambda attested, **kw: withdrawn_calls.append({"attested": attested, **kw}),
        )
        monkeypatch.setattr(
            update_mod,
            "_run_installer",
            lambda argv, executable=None: installer_calls.append(list(argv)) or 0,
        )

        assert update_mod.install_repair_command(force=True, services=False) == 1
        assert "sessions are busy" in capsys.readouterr().err
        assert attested_calls == []
        assert withdrawn_calls == []
        assert installer_calls == []

        # 2. Failed in-place repair withdraws the staged doomed-runtime attestation.
        monkeypatch.setattr(update_mod, "_admit_install", lambda: None)
        monkeypatch.setattr(update_mod, "_run_installer", lambda argv, executable=None: 1)

        assert update_mod.install_repair_command(force=True, services=False) == 1
        capsys.readouterr()
        assert len(attested_calls) == 1
        assert attested_calls[0]["root"] == pip_venv
        assert attested_calls[0]["mechanism"] == update_mod.MECHANISM_IN_PLACE_INSTALL
        assert attested_calls[0]["actor"] == update_mod.ACTOR_REPAIR
        assert len(withdrawn_calls) == 1
        assert withdrawn_calls[0]["attested"] == [("rec", pip_venv)]
        assert withdrawn_calls[0]["mechanism"] == update_mod.MECHANISM_IN_PLACE_INSTALL

        # 3. Successful in-place repair keeps the staged attestation (no withdrawal).
        attested_calls.clear()
        withdrawn_calls.clear()
        monkeypatch.setattr(update_mod, "_run_installer", lambda argv, executable=None: 0)
        monkeypatch.setattr(
            update_mod,
            "_verify_in_place_install",
            lambda root: _healthy_report(root, version="0.117.14"),
        )

        assert update_mod.install_repair_command(force=True, services=False) == 0
        capsys.readouterr()
        assert len(attested_calls) == 1
        assert withdrawn_calls == []

    def test_install_rollback_auto_selects_newest_healthy_skipping_unfinished_and_broken(
        self,
        isolated_home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        older_good = _make_generation("20261204T000001Z-oldgood", "0.117.11")
        newer_good = _make_generation("20261204T000002Z-newgood", "0.117.12")
        broken_prev = _make_generation("20261204T000003Z-broken", "0.117.13")
        unfinished = _make_generation("20261204T000004Z-wip", "0.117.14", unfinished=True)
        current_bad = _make_generation("20261204T000005Z-current", "0.117.14")
        update_mod.flip_pointer(current_bad)

        monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: True)

        def fake_verify(root: Path) -> InstallHealthReport:
            text = str(root)
            if newer_good.name in text:
                return _healthy_report(root, version="0.117.12")
            if older_good.name in text:
                return _healthy_report(root, version="0.117.11")
            return _unhealthy_report(root)

        monkeypatch.setattr(install_health, "verify_install_root", fake_verify)

        assert update_mod.install_rollback_command(generation=None, services=False) == 0
        assert update_mod.current_generation() == newer_good.resolve()
        # Rollback never deletes any generation on disk.
        remaining = {p.name for p in update_mod.generations_dir().iterdir()}
        assert remaining == {
            older_good.name,
            newer_good.name,
            broken_prev.name,
            unfinished.name,
            current_bad.name,
        }
        out = capsys.readouterr().out
        assert current_bad.name in out and newer_good.name in out

    def test_install_rollback_explicit_target_and_path_traversal_rejection(
        self,
        isolated_home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        target = _make_generation("20261204T000001Z-target", "0.117.12")
        current = _make_generation("20261204T000002Z-current", "0.117.14")
        update_mod.flip_pointer(current)
        monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: True)
        monkeypatch.setattr(
            install_health,
            "verify_install_root",
            lambda root: _healthy_report(root, version="0.117.12"),
        )

        # Path traversal attacks are refused cleanly before touching current.
        for bad_name in ("../outside", "a/b", "..", ".", "a\\b"):
            assert update_mod.install_rollback_command(generation=bad_name, services=False) == 1
            assert update_mod.current_generation() == current.resolve()
            capsys.readouterr()

        # Valid explicit generation succeeds.
        assert update_mod.install_rollback_command(generation=target.name, services=False) == 0
        assert update_mod.current_generation() == target.resolve()
        out = capsys.readouterr().out
        assert target.name in out

    def test_install_rollback_refuses_non_generation_layout(
        self,
        isolated_home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: False)
        assert update_mod.install_rollback_command(generation=None, services=False) == 1
        assert "generation layout" in capsys.readouterr().err

    def test_install_rollback_probes_candidates_outside_install_lock_and_guards_races(
        self,
        isolated_home: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        prev_good = _make_generation("20261204T000001Z-good", "0.117.12")
        cur_bad = _make_generation("20261204T000002Z-bad", "0.117.14")
        update_mod.flip_pointer(cur_bad)
        monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: True)

        events: list[tuple[str, str]] = []
        lock_depth = 0
        real_tx = install_transaction.transaction

        @contextmanager
        def tracking_tx(root: Path, *, operation: str, timeout: float = 10.0):
            nonlocal lock_depth
            lock_depth += 1
            events.append(("lock_enter", operation))
            try:
                with real_tx(root, operation=operation, timeout=timeout):
                    yield
            finally:
                events.append(("lock_exit", operation))
                lock_depth -= 1

        def tracking_verify(root: Path) -> InstallHealthReport:
            assert lock_depth == 0, "candidate probing must run outside install.lock"
            events.append(("verify", root.name))
            return _healthy_report(root, version="0.117.12")

        monkeypatch.setattr(install_transaction, "transaction", tracking_tx)
        monkeypatch.setattr(install_health, "verify_install_root", tracking_verify)

        assert update_mod.install_rollback_command(generation=None, services=False) == 0
        assert events[0][0] == "verify"
        assert events[1] == ("lock_enter", "rollback generation")
        assert events[-1] == ("lock_exit", "rollback generation")
        assert update_mod.current_generation() == prev_good.resolve()
        capsys.readouterr()

        # Race 1: current moves concurrently while probing candidates.
        other_gen = _make_generation("20261204T000003Z-concurrent", "0.117.15")
        update_mod.flip_pointer(cur_bad)

        def racing_flip_verify(root: Path) -> InstallHealthReport:
            update_mod.flip_pointer(other_gen)
            return _healthy_report(root, version="0.117.12")

        monkeypatch.setattr(install_health, "verify_install_root", racing_flip_verify)
        assert update_mod.install_rollback_command(generation=prev_good.name, services=False) == 1
        assert "changed while probing" in capsys.readouterr().err
        assert update_mod.current_generation() == other_gen.resolve()

        # Race 2: candidate target disappears concurrently before lock acquisition.
        vanishing = _make_generation("20261204T000004Z-vanishing", "0.117.16")

        def racing_delete_verify(root: Path) -> InstallHealthReport:
            shutil.rmtree(vanishing)
            return _healthy_report(root, version="0.117.16")

        monkeypatch.setattr(install_health, "verify_install_root", racing_delete_verify)
        assert update_mod.install_rollback_command(generation=vanishing.name, services=False) == 1
        assert "no longer available" in capsys.readouterr().err
        assert update_mod.current_generation() == other_gen.resolve()

    def test_cli_parser_accepts_check_repair_and_rollback(self) -> None:
        parser = cli.build_cli_parser()

        args_check = parser.parse_args(["install", "check"])
        assert args_check.subcommand == "install"
        assert args_check.install_command == "check"

        args_repair = parser.parse_args(["install", "repair", "--force", "--no-services"])
        assert args_repair.install_command == "repair"
        assert args_repair.force is True
        assert args_repair.no_services is True

        args_rb = parser.parse_args(
            ["install", "rollback", "20261204T000001Z-abc", "--no-services"]
        )
        assert args_rb.install_command == "rollback"
        assert args_rb.generation == "20261204T000001Z-abc"
        assert args_rb.no_services is True

        args_rb_auto = parser.parse_args(["install", "rollback"])
        assert args_rb_auto.install_command == "rollback"
        assert args_rb_auto.generation is None
        assert args_rb_auto.no_services is False
