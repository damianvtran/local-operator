"""Phase 18A: pinned ``lop update --target-version <VERSION>`` tests."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from local_operator import update as update_mod
from local_operator.mobile import install as install_mod
from local_operator.update import (
    DOWNGRADE_NOTE,
    InstallKind,
    UpdateError,
    installer_invocation,
    perform_upgrade,
    rescue_installer_invocation,
    update_command,
)

_SHA256 = "a" * 64


@pytest.fixture(autouse=True)
def _isolate_update_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep all unit tests isolated from host config, generation root, launchd, and services."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(update_mod, "stable_root", lambda: tmp_path / "lop-stable")
    monkeypatch.setattr(update_mod, "_services_refusal", lambda *a, **k: None)
    monkeypatch.setattr(update_mod, "_repair_refusal", lambda *a, **k: None)
    monkeypatch.setattr(install_mod, "_supervised_pid", lambda: None)


def _wheel_doc(
    version: str,
    *,
    yanked: bool = False,
    wheel_yanked: bool = False,
    macos_wheel: bool = True,
    pure_wheel: bool = True,
    sdist_only: bool = False,
    digest: str = _SHA256,
) -> dict[str, Any]:
    """Synthetic PyPI per-release JSON document matching ``_pypi_release_document``."""
    urls: list[dict[str, Any]] = []
    if sdist_only:
        urls.append(
            {
                "packagetype": "sdist",
                "filename": f"local_operator-{version}.tar.gz",
                "url": f"https://files.pythonhosted.org/packages/local_operator-{version}.tar.gz",
                "digests": {"sha256": digest},
                "yanked": wheel_yanked,
            }
        )
    else:
        if macos_wheel:
            urls.append(
                {
                    "packagetype": "bdist_wheel",
                    "filename": f"local_operator-{version}-py3-none-macosx_11_0_universal2.whl",
                    "url": (
                        "https://files.pythonhosted.org/packages/"
                        f"local_operator-{version}-py3-none-macosx_11_0_universal2.whl"
                    ),
                    "digests": {"sha256": digest},
                    "yanked": wheel_yanked,
                }
            )
        if pure_wheel:
            urls.append(
                {
                    "packagetype": "bdist_wheel",
                    "filename": f"local_operator-{version}-py3-none-any.whl",
                    "url": (
                        "https://files.pythonhosted.org/packages/"
                        f"local_operator-{version}-py3-none-any.whl"
                    ),
                    "digests": {"sha256": digest},
                    "yanked": wheel_yanked,
                }
            )
    return {
        "info": {"version": version, "yanked": yanked},
        "urls": urls,
    }


def _last_report(stdout: str) -> dict[str, Any]:
    lines = [line for line in stdout.strip().splitlines() if line.strip()]
    assert lines, "expected a terminal update_report JSON line on stdout"
    return json.loads(lines[-1])["update_report"]


# ---------------------------------------------------------------------------
# CLI parsing & routing
# ---------------------------------------------------------------------------


def test_main_dispatches_target_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """``lop update --target-version <VERSION>`` routes verbatim to ``update_command``."""
    from local_operator.cli import main

    monkeypatch.setattr("sys.argv", ["lop", "update", "--target-version", "0.136.36"])
    with patch("local_operator.update.update_command", return_value=0) as cmd:
        assert main() == 0
        cmd.assert_called_once_with(
            check=False,
            refresh_daemons=False,
            services_only=False,
            refresh_mobile=False,
            from_snapshot=None,
            target_version="0.136.36",
            services=True,
            allow_downgrade=False,
            roll=True,
        )


def test_main_dispatches_target_version_with_allow_downgrade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--target-version`` pairs cleanly with ``--allow-downgrade`` and ``--no-services``."""
    from local_operator.cli import main

    monkeypatch.setattr(
        "sys.argv",
        [
            "lop",
            "update",
            "--target-version",
            "0.136.35",
            "--allow-downgrade",
            "--no-services",
            "--no-roll",
        ],
    )
    with patch("local_operator.update.update_command", return_value=0) as cmd:
        assert main() == 0
        cmd.assert_called_once_with(
            check=False,
            refresh_daemons=False,
            services_only=False,
            refresh_mobile=False,
            from_snapshot=None,
            target_version="0.136.35",
            services=False,
            allow_downgrade=True,
            roll=False,
        )


# ---------------------------------------------------------------------------
# Conflicting flag refusals (fail closed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "expected_fragment"),
    [
        ({"check": True}, "--check"),
        ({"from_snapshot": "main"}, "--from-snapshot"),
        ({"refresh_daemons": True}, "--refresh-daemons"),
        ({"refresh_mobile": True}, "--refresh-mobile"),
    ],
)
def test_target_version_refuses_conflicting_flags(
    kwargs: dict[str, Any],
    expected_fragment: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Conflicting flags fail closed BEFORE running refresh children or hitting PyPI."""
    with (
        patch.object(update_mod, "_run_refresh_child") as refresh_child,
        patch.object(update_mod, "_pypi_release_document") as pypi,
        patch.object(update_mod, "check_latest") as latest,
        patch.object(update_mod, "perform_upgrade") as upgrade,
    ):
        rc = update_command(target_version="0.136.36", **kwargs)

    assert rc == 1
    refresh_child.assert_not_called()
    pypi.assert_not_called()
    latest.assert_not_called()
    upgrade.assert_not_called()

    captured = capsys.readouterr()
    assert expected_fragment in captured.err
    report = _last_report(captured.out)
    assert report["ok"] is False
    assert report["failure"]["kind"] == "refused"
    assert report["failure"]["exit_code"] == 1


# ---------------------------------------------------------------------------
# Strict PEP 440 target-version validation (fail closed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_version",
    [
        "",
        "   ",
        " 0.136.36",
        "0.136.36 ",
        "0.136.36\n",
        "0.136.36 0.136.37",
        "==0.136.36",
        ">=0.136.36",
        "!=0.136.36",
        "~=0.136.36",
        "0.136.36,<0.137.0",
        "0.136.36; os_name=='posix'",
        "https://evil.example/local_operator-0.136.36-py3-none-any.whl",
        "/tmp/local_operator-0.136.36-py3-none-any.whl",
        "../0.136.36",
        "-0.136.36",
        "--extra-index-url=https://evil.example",
        "0.136.36+local",
        "v0.136.36",
        "0.0136.36",
        "latest",
    ],
)
def test_target_version_rejects_invalid_or_injected_versions(
    bad_version: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invalid, non-canonical, whitespace, path, URL, or specifier strings fail closed."""
    with (
        patch.object(update_mod, "_pypi_release_document") as pypi,
        patch.object(update_mod, "check_latest") as latest,
        patch.object(update_mod, "perform_upgrade") as upgrade,
    ):
        rc = update_command(target_version=bad_version)

    assert rc == 1
    pypi.assert_not_called()
    latest.assert_not_called()
    upgrade.assert_not_called()

    captured = capsys.readouterr()
    assert "invalid --target-version" in captured.err
    report = _last_report(captured.out)
    assert report["ok"] is False
    assert report["failure"]["kind"] == "refused"


@pytest.mark.parametrize(
    "good_version",
    [
        "0.136.36",
        "0.136.37rc1",
        "0.136.37a1",
        "0.136.37b2",
        "0.136.36.post1",
        "0.136.37.dev0",
    ],
)
def test_parse_target_version_accepts_canonical_pep440(good_version: str) -> None:
    parsed = update_mod._parse_target_version(good_version)
    assert parsed is not None
    assert parsed[0] == good_version


# ---------------------------------------------------------------------------
# Downgrade policy
# ---------------------------------------------------------------------------


def test_target_version_refuses_downgrade_without_allow_downgrade(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Downgrading is refused BEFORE consulting PyPI unless ``--allow-downgrade`` is set."""
    with (
        patch.object(update_mod, "installed_version", return_value="0.136.36"),
        patch.object(update_mod, "_pypi_release_document") as pypi,
        patch.object(update_mod, "perform_upgrade") as upgrade,
    ):
        rc = update_command(target_version="0.136.35")

    assert rc == 1
    pypi.assert_not_called()
    upgrade.assert_not_called()

    captured = capsys.readouterr()
    assert "refusing to downgrade" in captured.err
    assert "--allow-downgrade" in captured.err
    report = _last_report(captured.out)
    assert report["ok"] is False
    assert report["install_version"] == "0.136.36"
    assert report["target"] == "0.136.35"
    assert report["failure"]["kind"] == "refused"


def test_target_version_refuses_prerelease_downgrade_without_allow_downgrade(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """PEP 440 ordering treats 0.136.36rc1 < 0.136.36 as a downgrade."""
    with (
        patch.object(update_mod, "installed_version", return_value="0.136.36"),
        patch.object(update_mod, "_pypi_release_document") as pypi,
        patch.object(update_mod, "perform_upgrade") as upgrade,
    ):
        rc = update_command(target_version="0.136.36rc1")

    assert rc == 1
    pypi.assert_not_called()
    upgrade.assert_not_called()
    assert _last_report(capsys.readouterr().out)["failure"]["kind"] == "refused"


def test_target_version_allows_downgrade_with_flag_and_records_note(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--allow-downgrade`` warns on stderr, passes ``DOWNGRADE_NOTE``, and pins exact target."""
    doc = _wheel_doc("0.136.35")
    with (
        patch.object(update_mod, "installed_version", return_value="0.136.36"),
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "is_git_snapshot", return_value=False),
        patch.object(update_mod, "_pypi_release_document", return_value=(doc, "")),
        patch.object(update_mod, "check_latest") as check_latest_mock,
        patch.object(update_mod, "perform_upgrade", return_value="0.136.35") as upgrade,
        patch.object(update_mod, "_services_stage", return_value=None) as stage,
    ):
        rc = update_command(target_version="0.136.35", allow_downgrade=True)

    assert rc == 0
    check_latest_mock.assert_not_called()
    stage.assert_called_once_with(installed=True)
    upgrade.assert_called_once()
    kwargs = upgrade.call_args.kwargs
    assert kwargs["target"] == "0.136.35"
    assert kwargs["target_mode"] == "exact"
    assert kwargs["note"] == DOWNGRADE_NOTE
    assert kwargs["publication"].target == "0.136.35"
    assert kwargs["publication"].mode == "exact"

    captured = capsys.readouterr()
    assert "warning: downgrading on purpose" in captured.err
    assert DOWNGRADE_NOTE in captured.err
    report = _last_report(captured.out)
    assert report["ok"] is True
    assert report["install_version"] == "0.136.35"
    assert report["target"] == "0.136.35"


# ---------------------------------------------------------------------------
# Already-on-target behavior
# ---------------------------------------------------------------------------


def test_target_version_already_on_target_still_runs_services_tail(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When ``installed == target_version``, skip install but still roll stale daemons."""
    with (
        patch.object(update_mod, "installed_version", return_value="0.136.36"),
        patch.object(update_mod, "perform_upgrade") as upgrade,
        patch.object(update_mod, "_pypi_release_document") as pypi,
        patch.object(update_mod, "_services_stage", return_value=None) as stage,
    ):
        rc = update_command(target_version="0.136.36")

    assert rc == 0
    upgrade.assert_not_called()
    pypi.assert_not_called()
    stage.assert_called_once_with()

    captured = capsys.readouterr()
    assert "0.136.36" in captured.out
    report = _last_report(captured.out)
    assert report["ok"] is True
    assert report["install_version"] == "0.136.36"
    assert report["target"] == "0.136.36"


# ---------------------------------------------------------------------------
# PyPI publication / wheel availability gates (never falls back to latest)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("doc_return", "expected_kind"),
    [
        ((None, "PyPI does not serve it"), "publication"),
        ((None, "PyPI's answer did not match the release"), "publication"),
        ((None, "PyPI could not be reached to check it"), "network"),
        ((_wheel_doc("0.136.37", yanked=True), ""), "publication"),
        ((_wheel_doc("0.136.37", wheel_yanked=True), ""), "publication"),
        ((_wheel_doc("0.136.37", sdist_only=True), ""), "publication"),
    ],
)
def test_target_version_refuses_unready_or_unpublished_pypi_release(
    doc_return: tuple[dict[str, Any] | None, str],
    expected_kind: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Unpublished, yanked, or unready target fails cleanly and NEVER substitutes latest."""
    with (
        patch.object(update_mod, "installed_version", return_value="0.136.36"),
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "_pypi_release_document", return_value=doc_return),
        patch.object(update_mod, "check_latest") as latest,
        patch.object(update_mod, "_fetch_pypi_read") as fetch_latest,
        patch.object(update_mod, "perform_upgrade") as upgrade,
    ):
        rc = update_command(target_version="0.136.37")

    assert rc == 1
    latest.assert_not_called()
    fetch_latest.assert_not_called()
    upgrade.assert_not_called()

    report = _last_report(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["target"] == "0.136.37"
    assert report["failure"]["kind"] == expected_kind


def test_target_version_refuses_missing_macos_universal2_wheel(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """On macOS, a release with only a pure wheel (no universal2 wheel) is refused."""
    monkeypatch.setattr(update_mod, "_HOST_IS_MACOS", True)
    doc = _wheel_doc("0.136.37", macos_wheel=False, pure_wheel=True)
    with (
        patch.object(update_mod, "installed_version", return_value="0.136.36"),
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "_pypi_release_document", return_value=(doc, "")),
        patch.object(update_mod, "perform_upgrade") as upgrade,
    ):
        rc = update_command(target_version="0.136.37")

    assert rc == 1
    upgrade.assert_not_called()
    report = _last_report(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["failure"]["kind"] == "publication"


# ---------------------------------------------------------------------------
# Pinned install strictly older than PyPI latest (never substitutes latest!)
# ---------------------------------------------------------------------------


def test_target_version_installs_exact_version_even_when_newer_latest_exists(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Real generation pipeline installs pinned 0.136.37 even while PyPI latest is 0.136.38."""
    stable = tmp_path / "lop-stable"
    bin_dir = tmp_path / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(update_mod, "_HOST_IS_MACOS", False)
    monkeypatch.setattr(update_mod, "stable_root", lambda: stable)
    monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: True)
    monkeypatch.setattr(update_mod, "install_kind", lambda **_k: InstallKind.UV_TOOL)
    monkeypatch.setattr(update_mod, "installed_version", lambda: "0.136.36")
    monkeypatch.setattr(update_mod, "is_git_snapshot", lambda: False)
    monkeypatch.setattr(update_mod, "_verify_candidate_runtime", lambda _gen: None)
    monkeypatch.setattr(update_mod, "_verify_signed_candidate", lambda _gen, _mode: None)
    monkeypatch.setattr(update_mod, "ensure_daemon_image", lambda _gen=None: None)
    monkeypatch.setattr(update_mod, "_publish_team_runtime", lambda *_a, **_k: None)
    monkeypatch.setattr(update_mod, "_services_stage", lambda **_k: None)

    wheel_bytes = b"fake-wheel-0.136.37"
    wheel_sha = hashlib.sha256(wheel_bytes).hexdigest()
    doc = _wheel_doc("0.136.37", macos_wheel=False, pure_wheel=True, digest=wheel_sha)

    def _pypi_doc(version: str, *, client: Any | None = None) -> tuple[dict[str, Any] | None, str]:
        assert version == "0.136.37", f"must query exact target, got {version}"
        return doc, ""

    # PyPI "latest" is strictly newer (0.136.38) — pinned update must NEVER touch it!
    monkeypatch.setattr(
        update_mod,
        "_fetch_pypi_read",
        lambda **_k: (_ for _ in ()).throw(AssertionError("must not query PyPI latest")),
    )
    monkeypatch.setattr(update_mod, "_pypi_release_document", _pypi_doc)

    def _fake_download(generation: Path, built: update_mod.PublicationEvidence) -> Path:
        assert built.target == "0.136.37"
        assert built.mode == "exact"
        dest = update_mod._candidate_artifact(generation, built)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(wheel_bytes)
        return dest

    monkeypatch.setattr(update_mod, "_download_candidate_artifact", _fake_download)

    observed_argvs: list[list[str]] = []

    def _fake_run_installer_env(argv: list[str], env: dict[str, str], on_output: Any = None) -> int:
        observed_argvs.append(list(argv))
        # Populate a realistic dist-info + direct_url.json inside the candidate generation.
        tool_dir = Path(env["UV_TOOL_DIR"]) / "local-operator"
        py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
        sp = tool_dir / "lib" / py_ver / "site-packages"
        dist_info = sp / "local_operator-0.136.37.dist-info"
        dist_info.mkdir(parents=True, exist_ok=True)
        (dist_info / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: local-operator\nVersion: 0.136.37\n",
            encoding="utf-8",
        )
        artifact_path = Path(argv[argv.index("--from") + 1])
        (dist_info / "direct_url.json").write_text(
            json.dumps({"url": artifact_path.resolve().as_uri()}),
            encoding="utf-8",
        )
        tool_bin = Path(env["UV_TOOL_BIN_DIR"])
        tool_bin.mkdir(parents=True, exist_ok=True)
        (tool_bin / "lop").write_text("#!/bin/sh\n", encoding="utf-8")
        return 0

    monkeypatch.setattr(update_mod, "_run_installer_env", _fake_run_installer_env)

    rc = update_command(target_version="0.136.37")
    assert rc == 0
    assert observed_argvs, "uv installer should have run"
    from_arg = observed_argvs[0][observed_argvs[0].index("--from") + 1]
    assert "local_operator-0.136.37-py3-none-any.whl" in from_arg
    assert update_mod.generation_version(update_mod.current_generation()) == "0.136.37"

    report = _last_report(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["target"] == "0.136.37"
    assert report["install_version"] == "0.136.37"


def test_target_version_fails_closed_if_installer_reports_wrong_version(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """If the installer returns a different version than requested, refuse before report."""
    doc = _wheel_doc("0.136.37")
    with (
        patch.object(update_mod, "installed_version", return_value="0.136.36"),
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(update_mod, "is_git_snapshot", return_value=False),
        patch.object(update_mod, "_pypi_release_document", return_value=(doc, "")),
        patch.object(update_mod, "perform_upgrade", return_value="0.136.38"),
        patch.object(update_mod, "_services_stage") as stage,
    ):
        rc = update_command(target_version="0.136.37")

    assert rc == 1
    stage.assert_not_called()
    report = _last_report(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["target"] == "0.136.37"
    assert report["failure"]["kind"] == "refused"


def test_target_version_refuses_editable_and_unknown_install_kinds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Editable and unknown installs fail closed on --target-version without touching PyPI."""
    for kind in (InstallKind.EDITABLE, InstallKind.UNKNOWN):
        with (
            patch.object(update_mod, "installed_version", return_value="0.136.36"),
            patch.object(update_mod, "install_kind", return_value=kind),
            patch.object(update_mod, "_pypi_release_document") as pypi,
            patch.object(update_mod, "perform_upgrade") as upgrade,
        ):
            rc = update_command(target_version="0.136.37")
        assert rc == 1
        pypi.assert_not_called()
        upgrade.assert_not_called()
        report = _last_report(capsys.readouterr().out)
        assert report["ok"] is False
        assert report["failure"]["step"] == "environment"
        assert report["failure"]["kind"] == "refused"


def test_exact_mode_pins_pip_and_pipx_invocations(tmp_path: Path) -> None:
    """``target_mode="exact"`` pins ``local-operator==<target>`` for pip and pipx too."""
    seen: list[list[str]] = []

    def _run(argv: list[str]) -> int:
        seen.append(argv)
        return 0

    perform_upgrade(
        target="0.136.37",
        kind=InstallKind.PIP,
        target_mode="exact",
        run=_run,
        executable="/venv/bin/python",
        prefix=tmp_path,
    )
    assert seen[-1][-1] == "local-operator==0.136.37"

    perform_upgrade(
        target="0.136.37",
        kind=InstallKind.PIPX,
        target_mode="exact",
        run=_run,
        prefix=tmp_path,
    )
    assert seen[-1] == ["pipx", "install", "--force", "local-operator==0.136.37"]

    assert installer_invocation(InstallKind.PIPX, version="0.136.37")[0] == [
        "pipx",
        "install",
        "--force",
        "local-operator==0.136.37",
    ]
    assert rescue_installer_invocation(InstallKind.PIPX, version="0.136.37")[0] == [
        "pipx",
        "install",
        "--force",
        "local-operator==0.136.37",
    ]


def test_in_place_exact_upgrade_refuses_wrong_installed_dist_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """In-place ``target_mode="exact"`` fails closed if dist-info does not match ``target``."""
    monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: False)
    monkeypatch.setattr(update_mod, "stable_root", lambda: tmp_path / "stable")
    monkeypatch.setattr(update_mod, "_admit_install", lambda: None)
    monkeypatch.setattr(update_mod, "_refuse_unsafe_windows_installer", lambda _k: None)
    monkeypatch.setattr(update_mod, "_run_installer", lambda *_a, **_k: 0)
    monkeypatch.setattr(
        update_mod,
        "_verify_in_place_install",
        lambda _root: type("R", (), {"ok": True})(),
    )
    monkeypatch.setattr(
        update_mod,
        "_distribution_at",
        lambda _root: type("D", (), {"version": "0.136.38"})(),
    )
    monkeypatch.setattr(update_mod, "note_doomed_runtimes", lambda *_a, **_k: ())
    monkeypatch.setattr(update_mod, "withdraw_involuntary_stops", lambda *_a, **_k: None)

    with pytest.raises(UpdateError, match="not the requested 0.136.37"):
        perform_upgrade(
            target="0.136.37",
            kind=InstallKind.PIP,
            target_mode="exact",
            prefix=tmp_path,
        )


def test_in_place_exact_upgrade_nonzero_exit_preserves_exit_error_and_withdraws_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Round 1 MAJOR: non-zero in-place exit keeps exit error and withdraws stops once."""
    monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: False)
    monkeypatch.setattr(update_mod, "stable_root", lambda: tmp_path / "stable")
    monkeypatch.setattr(update_mod, "_admit_install", lambda: None)
    monkeypatch.setattr(update_mod, "_refuse_unsafe_windows_installer", lambda _k: None)
    monkeypatch.setattr(update_mod, "_run_installer", lambda *_a, **_k: 1)
    monkeypatch.setattr(
        update_mod,
        "_distribution_at",
        lambda _root: type("D", (), {"version": "0.136.36"})(),
    )
    monkeypatch.setattr(update_mod, "note_doomed_runtimes", lambda *_a, **_k: ("r1",))
    withdrawn: list[tuple[Any, str]] = []
    monkeypatch.setattr(
        update_mod,
        "withdraw_involuntary_stops",
        lambda attested, *, mechanism: withdrawn.append((attested, mechanism)),
    )

    with pytest.raises(UpdateError, match=r"^installer exited 1$"):
        perform_upgrade(
            target="0.136.37",
            kind=InstallKind.PIP,
            target_mode="exact",
            prefix=tmp_path,
        )
    assert len(withdrawn) == 1


def test_target_version_trailing_zero_does_not_short_circuit_already_on_target(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Round 1 MINOR-1: ``0.136.36.0`` must not bypass PyPI when ``0.136.36`` is installed."""
    with (
        patch.object(update_mod, "installed_version", return_value="0.136.36"),
        patch.object(update_mod, "install_kind", return_value=InstallKind.UV_TOOL),
        patch.object(
            update_mod,
            "_pypi_release_document",
            return_value=(None, "PyPI does not serve it"),
        ) as pypi,
        patch.object(update_mod, "_services_stage") as stage,
        patch.object(update_mod, "perform_upgrade") as upgrade,
    ):
        rc = update_command(target_version="0.136.36.0")

    assert rc == 1
    pypi.assert_called_once_with("0.136.36.0", client=None)
    stage.assert_not_called()
    upgrade.assert_not_called()
    report = _last_report(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["install_version"] == "0.136.36"
    assert report["target"] == "0.136.36.0"
    assert report["failure"]["kind"] == "publication"


def _seed_current_generation(stable: Path, version: str) -> Path:
    """Create a minimal finished generation and point ``stable/current`` at it."""
    gen = stable / "generations" / f"20270101T000000Z-{version}"
    install_root = update_mod._generation_install_root(gen)
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    dist_info = (
        install_root / "lib" / py_ver / "site-packages" / f"local_operator-{version}.dist-info"
    )
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: local-operator\nVersion: {version}\n",
        encoding="utf-8",
    )
    update_mod.write_source_marker(install_root, version=version)
    update_mod.flip_pointer(gen)
    return gen


def _setup_real_generation_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    target_version: str,
    installed_proc_version: str,
) -> Path:
    """Wire fake PyPI download + fake uv runner around the real generation pipeline."""
    stable = tmp_path / "lop-stable"
    bin_dir = tmp_path / ".local" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(update_mod, "_HOST_IS_MACOS", False)
    monkeypatch.setattr(update_mod, "stable_root", lambda: stable)
    monkeypatch.setattr(update_mod, "generation_layout_supported", lambda: True)
    monkeypatch.setattr(update_mod, "install_kind", lambda **_k: InstallKind.UV_TOOL)
    monkeypatch.setattr(update_mod, "installed_version", lambda: installed_proc_version)
    monkeypatch.setattr(update_mod, "is_git_snapshot", lambda: False)
    monkeypatch.setattr(update_mod, "_verify_candidate_runtime", lambda _gen: None)
    monkeypatch.setattr(update_mod, "_verify_signed_candidate", lambda _gen, _mode: None)
    monkeypatch.setattr(update_mod, "ensure_daemon_image", lambda _gen=None: None)
    monkeypatch.setattr(update_mod, "_publish_team_runtime", lambda *_a, **_k: None)
    monkeypatch.setattr(update_mod, "_services_stage", lambda **_k: None)

    wheel_bytes = f"fake-wheel-{target_version}".encode("utf-8")
    wheel_sha = hashlib.sha256(wheel_bytes).hexdigest()
    doc = _wheel_doc(target_version, macos_wheel=False, pure_wheel=True, digest=wheel_sha)

    monkeypatch.setattr(
        update_mod,
        "_pypi_release_document",
        lambda ver, *, client=None: (
            (doc, "") if ver == target_version else (None, "PyPI does not serve it")
        ),
    )

    def _fake_download(generation: Path, built: update_mod.PublicationEvidence) -> Path:
        dest = update_mod._candidate_artifact(generation, built)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(wheel_bytes)
        return dest

    monkeypatch.setattr(update_mod, "_download_candidate_artifact", _fake_download)

    def _fake_run_installer_env(argv: list[str], env: dict[str, str], on_output: Any = None) -> int:
        tool_dir = Path(env["UV_TOOL_DIR"]) / "local-operator"
        py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
        dist_info = (
            tool_dir
            / "lib"
            / py_ver
            / "site-packages"
            / f"local_operator-{target_version}.dist-info"
        )
        dist_info.mkdir(parents=True, exist_ok=True)
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: local-operator\nVersion: {target_version}\n",
            encoding="utf-8",
        )
        artifact_path = Path(argv[argv.index("--from") + 1])
        (dist_info / "direct_url.json").write_text(
            json.dumps({"url": artifact_path.resolve().as_uri()}),
            encoding="utf-8",
        )
        tool_bin = Path(env["UV_TOOL_BIN_DIR"])
        tool_bin.mkdir(parents=True, exist_ok=True)
        (tool_bin / "lop").write_text("#!/bin/sh\n", encoding="utf-8")
        return 0

    monkeypatch.setattr(update_mod, "_run_installer_env", _fake_run_installer_env)
    return stable


def test_target_version_real_generation_downgrade_writes_downgrade_allowed_marker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Round 1 MINOR-3: real ``install_into_generation`` + ``_check_promotion`` downgrade."""
    stable = _setup_real_generation_pipeline(
        monkeypatch,
        tmp_path,
        target_version="0.136.35",
        installed_proc_version="0.136.36",
    )
    _seed_current_generation(stable, "0.136.36")

    rc = update_command(target_version="0.136.35", allow_downgrade=True)
    assert rc == 0

    promoted = update_mod.current_generation()
    assert promoted is not None
    assert update_mod.generation_version(promoted) == "0.136.35"
    marker = (update_mod._generation_install_root(promoted) / ".lop-source").read_text(
        encoding="utf-8"
    )
    assert f"pypi 0.136.35 {DOWNGRADE_NOTE}" in marker

    captured = capsys.readouterr()
    assert "warning: downgrading on purpose" in captured.err
    report = _last_report(captured.out)
    assert report["ok"] is True
    assert report["install_version"] == "0.136.35"
    assert report["target"] == "0.136.35"


def test_target_version_downgrade_compares_against_current_generation_pointer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Round 1 MINOR-2: superseded process binary (0.136.35) vs live ``current`` (0.136.37)."""
    stable = _setup_real_generation_pipeline(
        monkeypatch,
        tmp_path,
        target_version="0.136.36",
        installed_proc_version="0.136.35",
    )
    _seed_current_generation(stable, "0.136.37")

    # Without --allow-downgrade: refused against live pointer 0.136.37 before PyPI.
    with patch.object(update_mod, "_pypi_release_document") as pypi:
        rc_refused = update_command(target_version="0.136.36")
    assert rc_refused == 1
    pypi.assert_not_called()
    refused_out = capsys.readouterr()
    assert "refusing to downgrade from 0.136.37 to 0.136.36" in refused_out.err
    refused_report = _last_report(refused_out.out)
    assert refused_report["ok"] is False
    assert refused_report["install_version"] == "0.136.37"
    assert refused_report["failure"]["kind"] == "refused"

    # With --allow-downgrade: propagates DOWNGRADE_NOTE so _check_promotion allows
    # 0.136.37 -> 0.136.36.
    rc_ok = update_command(target_version="0.136.36", allow_downgrade=True)
    assert rc_ok == 0
    promoted = update_mod.current_generation()
    assert promoted is not None
    assert update_mod.generation_version(promoted) == "0.136.36"
    marker = (update_mod._generation_install_root(promoted) / ".lop-source").read_text(
        encoding="utf-8"
    )
    assert f"pypi 0.136.36 {DOWNGRADE_NOTE}" in marker
    ok_report = _last_report(capsys.readouterr().out)
    assert ok_report["ok"] is True
    assert ok_report["install_version"] == "0.136.36"
    assert ok_report["target"] == "0.136.36"
