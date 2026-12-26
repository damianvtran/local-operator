"""Tests for Linux polkit branded policy/helper and Windows pre-UAC prelude.

No test here ever launches a real pkexec, sudo or MessageBoxW: `subprocess.run` is
replaced by recording stubs for `run_elevated`, while helper/bootstrap SHELL logic
is executed for real under `/bin/sh` inside `tmp_path` with a fake `install` shim on
`PATH` so unprivileged CI hosts can verify the exact copy/hash/atomic-rename flow.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from local_operator.i18n.resolve import shipped_locales
from local_operator.operator import elevate
from local_operator.operator import polkit_branding as pb
from local_operator.operator import trust

_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"


def test_policy_xml_well_formed_localized_and_auth_admin() -> None:
    raw = pb.build_policy_xml()
    assert raw.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE policyconfig PUBLIC ')
    assert "<!DOCTYPE policyconfig" in raw and "</policyconfig>" in raw

    root = ET.fromstring(raw)
    action = root.find("action")
    assert action is not None and action.attrib["id"] == "com.local-operator.operator.admin"

    defaults = action.find("defaults")
    assert defaults is not None
    for tag in ("allow_any", "allow_inactive", "allow_active"):
        child = defaults.find(tag)
        assert child is not None and child.text == "auth_admin", tag

    annotations = {a.attrib["key"]: a.text for a in action.findall("annotate")}
    assert annotations["org.freedesktop.policykit.exec.path"] == str(pb.HELPER_PATH)
    assert annotations["org.freedesktop.policykit.exec.allow_gui"] == "true"

    icon = action.find("icon_name")
    assert icon is not None and icon.text == "local-operator"

    descs = action.findall("description")
    msgs = action.findall("message")
    en_desc = [d for d in descs if _XML_LANG not in d.attrib]
    en_msg = [m for m in msgs if _XML_LANG not in m.attrib]
    assert len(en_desc) == 1 and en_desc[0].text == (
        "Manage Local Operator operator security settings on this computer"
    )
    assert len(en_msg) == 1 and en_msg[0].text == (
        "Local Operator needs administrator authorization to install or update its "
        "root-owned operator anchor. This proves a person is at this computer."
    )
    expected_non_en = [loc for loc in shipped_locales() if loc != "en"]
    assert {d.attrib[_XML_LANG] for d in descs if _XML_LANG in d.attrib} == set(expected_non_en)
    assert {m.attrib[_XML_LANG] for m in msgs if _XML_LANG in m.attrib} == set(expected_non_en)


def test_policy_xml_escapes_text_and_uses_locale_catalogue(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator.i18n import catalogues

    real_bytes = catalogues.catalogue_bytes

    def fake_bytes(locale: str, namespace: str) -> bytes:
        if namespace == "operator.pairing" and locale == "fr":
            return json.dumps(
                {
                    "operator.pairing.prompt.polkit_policy_description": "Config <A & B> «test»",
                    "operator.pairing.prompt.polkit_policy_message": "Message & <vérification>",
                }
            ).encode("utf-8")
        return real_bytes(locale, namespace)

    import local_operator.i18n.catalogues as cat_mod

    monkeypatch.setattr(cat_mod, "catalogue_bytes", fake_bytes)
    raw = pb.build_policy_xml()
    assert "Config &lt;A &amp; B&gt; «test»" in raw
    assert "Message &amp; &lt;vérification&gt;" in raw
    root = ET.fromstring(raw)
    action = root.find("action")
    assert action is not None
    fr_desc = [d.text for d in action.findall("description") if d.attrib.get(_XML_LANG) == "fr"]
    assert fr_desc == ["Config <A & B> «test»"]


def test_policy_xml_exec_path_tracks_monkeypatched_helper_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom = tmp_path / "custom-helper"
    monkeypatch.setattr(pb, "HELPER_PATH", custom)
    root = ET.fromstring(pb.build_policy_xml())
    action = root.find("action")
    assert action is not None
    ann = {a.attrib["key"]: a.text for a in action.findall("annotate")}
    assert ann["org.freedesktop.policykit.exec.path"] == str(custom)


def test_helper_script_sh_syntax_and_arg_gates_before_install(tmp_path: Path) -> None:
    script = pb.build_helper_script()
    check = subprocess.run(["sh", "-n"], input=script, text=True, capture_output=True)
    assert check.returncode == 0, check.stderr

    # Spy `install` on PATH: fails loudly if invoked by an invalid-arg run.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    spy_log = tmp_path / "install-called.log"
    spy = bin_dir / "install"
    spy.write_text(f'#!/bin/sh\necho called >> "{spy_log}"\nexit 99\n', encoding="utf-8")
    spy.chmod(0o755)

    digest = hashlib.sha256(b"anchor").hexdigest()
    bad_cases = [
        [],  # 0 args
        ["a", "b", digest, "root"],  # 4 args
        ["a", "b", digest, "root", "-", "extra"],  # 6 args
        ["-staged", str(tmp_path / "out"), digest, "root", "-"],
        [str(tmp_path / "staged"), "-target", digest, "root", "-"],
        ["", str(tmp_path / "out"), digest, "root", "-"],
        [str(tmp_path / "staged"), "", digest, "root", "-"],
        [str(tmp_path / "staged"), str(tmp_path / "out"), "abc", "root", "-"],
        [str(tmp_path / "staged"), str(tmp_path / "out"), "A" * 64, "root", "-"],
        [str(tmp_path / "staged"), str(tmp_path / "out"), "g" * 64, "root", "-"],
        [str(tmp_path / "staged"), str(tmp_path / "out"), digest, "nobody", "-"],
        [str(tmp_path / "staged"), str(tmp_path / "out"), digest, "root", "wrong"],
        [str(tmp_path / "staged"), str(tmp_path / "out"), digest, "root", "A" * 64],
    ]
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}"}
    for args in bad_cases:
        done = subprocess.run(
            ["sh", "-s", "--", *args], input=script, text=True, capture_output=True, env=env
        )
        assert done.returncode == 2, (args, done.returncode, done.stderr)
    assert not spy_log.exists(), "an invalid-argument run reached `install` before exiting 2"


@pytest.fixture()
def unprivileged_install_shim(tmp_path: Path) -> Path:
    """A fake `install` that drops `-o root -g <group>` so tests run without root."""
    bin_dir = tmp_path / "shim-bin"
    bin_dir.mkdir(exist_ok=True)
    shim = bin_dir / "install"
    shim.write_text(
        "#!/bin/sh\n"
        'args=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  case "$1" in\n'
        "    -o|-g) shift 2 ;;\n"
        "    *) args=\"$args $(printf '%s' \"$1\" | sed \"s/'/'\\\\''/g; s/.*/'&'/\")\"; shift ;;\n"
        "  esac\n"
        "done\n"
        'eval "exec /usr/bin/install $args"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)
    return bin_dir


def test_helper_script_positive_install_and_cas_pins(
    tmp_path: Path, unprivileged_install_shim: Path
) -> None:
    script = pb.build_helper_script()
    staged = tmp_path / "staging file.json"
    staged.write_bytes(b'{"anchor": true}')
    digest = hashlib.sha256(staged.read_bytes()).hexdigest()
    target = tmp_path / "sub dir" / "anchor.json"
    env = {
        **os.environ,
        "PATH": f"{unprivileged_install_shim}:{os.environ.get('PATH', '')}",
    }

    def run_helper(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["sh", "-s", "--", *args], input=script, text=True, capture_output=True, env=env
        )

    # 1. Fresh install with `-` (no expected_old pin) succeeds.
    done = run_helper(str(staged), str(target), digest, "wheel", "-")
    assert done.returncode == 0, done.stderr
    assert target.read_bytes() == b'{"anchor": true}'
    assert (target.stat().st_mode & 0o777) == 0o644

    # 2. Digest mismatch is refused BEFORE atomic mv (exit 3, target untouched).
    target.write_bytes(b"original")
    bad_digest = run_helper(str(staged), str(target), "0" * 64, "wheel", "-")
    assert bad_digest.returncode == 3, bad_digest.stderr
    assert target.read_bytes() == b"original"

    # 3. EXPECT_ABSENT (`absent` literal) refuses when target already exists (exit 3).
    cas_absent = run_helper(str(staged), str(target), digest, "wheel", trust.EXPECT_ABSENT)
    assert cas_absent.returncode == 3
    assert target.read_bytes() == b"original"

    # 4. Wrong expected_old hash refuses (exit 3); matching expected_old succeeds.
    wrong_old = run_helper(str(staged), str(target), digest, "wheel", "1" * 64)
    assert wrong_old.returncode == 3
    old_digest = hashlib.sha256(b"original").hexdigest()
    ok_replace = run_helper(str(staged), str(target), digest, "wheel", old_digest)
    assert ok_replace.returncode == 0, ok_replace.stderr
    assert target.read_bytes() == b'{"anchor": true}'


def _install_command(
    staging: Path, target: Path, digest: str, expected_old: str = "", *, group: str = "root"
) -> list[list[str]]:
    script = trust._POSIX_INSTALL_SCRIPT.replace("{hash}", "sha256sum")
    return [
        ["sudo", "install", "-d", "-m", "0755", "-o", "root", "-g", group, str(target.parent)],
        [
            "sudo",
            "sh",
            "-c",
            script,
            "lop-anchor-install",
            str(staging),
            str(target),
            digest,
            group,
            *([expected_old] if expected_old else []),
        ],
    ]


@pytest.mark.parametrize("helper_exists", [True, False])
def test_run_elevated_pkexec_uses_branded_helper_when_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, helper_exists: bool
) -> None:
    helper = tmp_path / "libexec" / "operator-admin"
    policy = tmp_path / "actions" / "policy.policy"
    if helper_exists:
        helper.parent.mkdir(parents=True)
        helper.write_text("#!/bin/sh\n", encoding="utf-8")
        helper.chmod(0o755)
    policy.parent.mkdir(parents=True, exist_ok=True)
    policy.write_text(pb.build_policy_xml(), encoding="utf-8")

    monkeypatch.setattr(pb, "HELPER_PATH", helper)
    monkeypatch.setattr(pb, "POLICY_PATH", policy)
    monkeypatch.setattr(sys, "platform", "linux")
    pkexec_bin = tmp_path / "pkexec"
    pkexec_bin.write_text("#!/bin/sh\nexit 99\n", encoding="utf-8")
    pkexec_bin.chmod(0o755)
    monkeypatch.setattr(elevate, "_PKEXEC_CANDIDATES_OVERRIDE", (str(pkexec_bin),))
    monkeypatch.setattr(elevate, "prompt_refusal", lambda **kwargs: None)

    calls: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 126 if helper_exists else 0, "", "")

    monkeypatch.setattr(elevate.subprocess, "run", fake_run)
    digest = "a" * 64
    command = _install_command(
        tmp_path / "staged", tmp_path / "dir" / "anchor.json", digest, "absent"
    )
    result = elevate.run_elevated(command, windows=False)

    assert len(calls) == 1, "exactly ONE pkexec prompt per elevation"
    if helper_exists:
        assert calls[0] == [
            str(pkexec_bin),
            str(helper),
            str(tmp_path / "staged"),
            str(tmp_path / "dir" / "anchor.json"),
            digest,
            "root",
            "absent",
        ]
        assert result.cancelled is True, "exit 126 from pkexec helper must map to cancelled"
    else:
        argv = calls[0]
        assert argv[:3] == [str(pkexec_bin), "sh", "-c"]
        assert argv[4:6] == ["lop-anchor-install", str(tmp_path / "staged")]
        assert result.cancelled is False and result.exit_code == 0


def test_symlink_helper_is_not_trusted_as_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_helper = tmp_path / "real-helper"
    real_helper.write_text("#!/bin/sh\n", encoding="utf-8")
    link_helper = tmp_path / "operator-admin"
    link_helper.symlink_to(real_helper)
    policy = tmp_path / "policy.policy"
    policy.write_text(pb.build_policy_xml(), encoding="utf-8")
    monkeypatch.setattr(pb, "HELPER_PATH", link_helper)
    monkeypatch.setattr(pb, "POLICY_PATH", policy)

    parsed = _install_command(tmp_path / "s", tmp_path / "t" / "a", "b" * 64)
    argv = pb.pkexec_install_argv("/usr/bin/pkexec", parsed)
    assert argv is not None
    assert argv[:3] == ["/usr/bin/pkexec", "sh", "-c"], "symlink helper must not be exec'd directly"


def test_run_elevated_first_run_bootstrap_installs_branding_and_anchor_for_real(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unprivileged_install_shim: Path
) -> None:
    """Execute the actual bootstrap argv end-to-end with real `/bin/sh` (unprivileged)."""
    helper_dest = tmp_path / "usr-local" / "operator-admin"
    policy_dest = tmp_path / "usr-share" / "policy.policy"
    icon_dest = tmp_path / "usr-share" / "icons" / "local-operator.png"
    monkeypatch.setattr(pb, "HELPER_PATH", helper_dest)
    monkeypatch.setattr(pb, "POLICY_PATH", policy_dest)
    monkeypatch.setattr(pb, "ICON_DEST", icon_dest)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(elevate, "prompt_refusal", lambda **kwargs: None)
    monkeypatch.setattr(elevate, "pkexec_path", lambda: "/usr/bin/pkexec")

    staged = tmp_path / "staged anchor.json"
    staged.write_bytes(b"real anchor bytes")
    digest = hashlib.sha256(staged.read_bytes()).hexdigest()
    target = tmp_path / "anchor root" / "operator.json"
    command = _install_command(staged, target, digest, trust.EXPECT_ABSENT)

    captured: list[list[str]] = []
    real_run = subprocess.run

    def run_via_sh(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        # argv is [pkexec, "sh", "-c", script, "lop-anchor-install", ...].
        # Drop argv[0] (`pkexec`) and run the exact `sh -c ...` tail with real `sh`.
        assert argv[0] == "/usr/bin/pkexec"
        captured.append(list(argv))
        env = {
            **os.environ,
            "PATH": f"{unprivileged_install_shim}:{os.environ.get('PATH', '')}",
        }
        return real_run(argv[1:], **{**kwargs, "env": env})

    monkeypatch.setattr(elevate.subprocess, "run", run_via_sh)
    result = elevate.run_elevated(command, windows=False)
    assert result.exit_code == 0 and not result.cancelled, result
    assert len(captured) == 1, "bootstrap must use ONE pkexec call (one polkit prompt)"

    assert helper_dest.is_file() and not helper_dest.is_symlink()
    assert policy_dest.is_file() and icon_dest.is_file()
    assert ET.fromstring(policy_dest.read_text(encoding="utf-8")) is not None
    assert icon_dest.read_bytes() == pb.ICON_SOURCE.read_bytes()
    assert target.read_bytes() == b"real anchor bytes"
    # Branded helper script landed executable and passes sh -n.
    assert os.access(helper_dest, os.X_OK)
    check = real_run(["sh", "-n", str(helper_dest)], capture_output=True)
    assert check.returncode == 0

    # Second run now finds helper+policy installed and invokes the helper directly.
    second_calls: list[list[str]] = []

    def fake_second(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        second_calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(elevate.subprocess, "run", fake_second)
    staged2 = tmp_path / "staged2.json"
    staged2.write_bytes(b"second anchor")
    digest2 = hashlib.sha256(staged2.read_bytes()).hexdigest()
    target2 = tmp_path / "anchor2.json"
    result2 = elevate.run_elevated(_install_command(staged2, target2, digest2), windows=False)
    assert result2.exit_code == 0 and len(second_calls) == 1
    assert second_calls[0][1] == str(helper_dest)


def test_icon_source_ships_as_package_data_and_survives_slim_wheel() -> None:
    """ICON_SOURCE must be real package-data that slim release wheels never drop.

    Regression: pointing ICON_SOURCE under mobile/web/src/assets made PyPI wheels
    lose the icon to slim_wheel while policy XML still declared `local-operator`.
    """
    pkg_root = Path(pb.__file__).resolve().parent.parent
    icon_path = pb.ICON_SOURCE.resolve()
    assert icon_path.is_file(), f"polkit icon missing on disk: {icon_path}"
    rel_to_pkg = icon_path.relative_to(pkg_root).as_posix()
    assert rel_to_pkg.startswith("mobile/static/")
    assert not rel_to_pkg.startswith("mobile/web/")

    # Prove pyproject.toml package-data globs actually cover ICON_SOURCE (and no
    # exclude-package-data rule removes it again).
    repo_root = Path(__file__).resolve().parents[3]
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    setuptools_cfg = pyproject["tool"]["setuptools"]
    patterns = setuptools_cfg["package-data"]["local_operator"]
    assert any(
        PurePosixPath(rel_to_pkg).match(p) for p in patterns
    ), f"{rel_to_pkg} is not matched by package-data local_operator globs: {patterns}"
    excludes = setuptools_cfg.get("exclude-package-data", {})
    exclude_patterns = [*excludes.get("*", []), *excludes.get("local_operator", [])]
    assert not any(PurePosixPath(rel_to_pkg).match(p) for p in exclude_patterns)

    # Exercise slim_wheel's real drop rules with a built bundle present; include the
    # old mobile/web/src path as a positive control proving the drop pass is active.
    slim_path = repo_root / "scripts" / "slim_wheel.py"
    slim_spec = importlib.util.spec_from_file_location("slim_wheel_polkit_test", slim_path)
    assert slim_spec is not None and slim_spec.loader is not None
    slim_mod = importlib.util.module_from_spec(slim_spec)
    sys.modules[slim_spec.name] = slim_mod
    try:
        slim_spec.loader.exec_module(slim_mod)
    finally:
        sys.modules.pop(slim_spec.name, None)

    arc_icon = f"local_operator/{rel_to_pkg}"
    arc_old_icon = "local_operator/mobile/web/src/assets/brand-icon.png"
    infos = [
        zipfile.ZipInfo("local_operator/mobile/web/dist/index.html"),
        zipfile.ZipInfo("local_operator/mobile/web/dist/assets/index.js"),
        zipfile.ZipInfo(arc_old_icon),
        zipfile.ZipInfo(arc_icon),
    ]
    dropped = {i.filename for i in slim_mod.web_inputs_to_drop(infos)}
    assert arc_old_icon in dropped
    assert arc_icon not in dropped


def test_icon_source_matches_web_brand_and_is_128px_rgba_png() -> None:
    """The shipped polkit PNG stays byte-identical to the web brand mark."""
    pkg_root = Path(pb.__file__).resolve().parent.parent
    web_icon = pkg_root / "mobile" / "web" / "src" / "assets" / "brand-icon.png"
    assert web_icon.is_file()
    data = pb.ICON_SOURCE.read_bytes()
    assert data == web_icon.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    # IHDR: width (16:20), height (20:24), bit depth (24), colour type (25; 6 = RGBA).
    assert int.from_bytes(data[16:20], "big") == 128
    assert int.from_bytes(data[20:24], "big") == 128
    assert data[25] == 6
    assert len(data) > 10_000


def test_bootstrap_installs_policy_and_icon_from_slim_wheel_layout(
    tmp_path: Path, unprivileged_install_shim: Path
) -> None:
    """Run the real bootstrap shell from a package copy with NO mobile/web/ tree."""
    slim_pkg = tmp_path / "slim-site" / "local_operator"
    slim_module_path = slim_pkg / "operator" / "polkit_branding.py"
    slim_module_path.parent.mkdir(parents=True)
    slim_module_path.write_bytes(Path(pb.__file__).read_bytes())
    slim_icon = slim_pkg / "mobile" / "static" / "brand-icon.png"
    slim_icon.parent.mkdir(parents=True)
    slim_icon.write_bytes(pb.ICON_SOURCE.read_bytes())
    # mobile/web/ is intentionally ABSENT, as in an installed slim wheel.
    assert not (slim_pkg / "mobile" / "web").exists()

    spec = importlib.util.spec_from_file_location("polkit_branding_slim_wheel", slim_module_path)
    assert spec is not None and spec.loader is not None
    slim_pb = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = slim_pb
    try:
        spec.loader.exec_module(slim_pb)
        assert slim_pb.ICON_SOURCE.resolve() == slim_icon.resolve()
        assert slim_pb.ICON_SOURCE.is_file()

        helper_dest = tmp_path / "usr-local" / "operator-admin"
        policy_dest = tmp_path / "usr-share" / "policy.policy"
        icon_dest = tmp_path / "usr-share" / "icons" / "local-operator.png"
        setattr(slim_pb, "HELPER_PATH", helper_dest)
        setattr(slim_pb, "POLICY_PATH", policy_dest)
        setattr(slim_pb, "ICON_DEST", icon_dest)
        script = slim_pb.build_bootstrap_script()
    finally:
        sys.modules.pop(spec.name, None)

    assert "# Install icon branding payload best-effort." in script

    staged = tmp_path / "staged.json"
    staged.write_bytes(b"slim wheel anchor bytes")
    digest = hashlib.sha256(staged.read_bytes()).hexdigest()
    target = tmp_path / "anchor root" / "operator.json"
    # Same `sh -c <script> lop-anchor-install ...` tail run by pkexec, with the
    # unprivileged `install` shim dropping `-o root -g <group>`.
    result = subprocess.run(
        [
            "sh",
            "-c",
            script,
            "lop-anchor-install",
            str(staged),
            str(target),
            digest,
            "root",
            trust.EXPECT_ABSENT,
        ],
        env={**os.environ, "PATH": f"{unprivileged_install_shim}:{os.environ.get('PATH', '')}"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert helper_dest.is_file()
    assert policy_dest.is_file()
    assert ET.fromstring(policy_dest.read_text(encoding="utf-8")) is not None
    assert icon_dest.is_file()
    icon_written = icon_dest.read_bytes()
    assert icon_written.startswith(b"\x89PNG\r\n\x1a\n") and len(icon_written) > 10_000
    assert icon_written == slim_icon.read_bytes()
    assert target.read_bytes() == b"slim wheel anchor bytes"


def test_run_elevated_fallback_shapes_and_non_pkexec_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pb, "HELPER_PATH", tmp_path / "absent-helper")
    monkeypatch.setattr(pb, "POLICY_PATH", tmp_path / "absent-policy")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(elevate, "prompt_refusal", lambda **kwargs: None)
    monkeypatch.setattr(elevate, "pkexec_path", lambda: "/usr/bin/pkexec")

    seen: list[list[str]] = []
    monkeypatch.setattr(
        elevate.subprocess,
        "run",
        lambda argv, **k: seen.append(list(argv)) or subprocess.CompletedProcess(argv, 0, "", ""),
    )
    from local_operator.operator import format_install_commands

    # Non-anchor command: unchanged generic pkexec sh -c fallback.
    other = [["sudo", "true"], ["sudo", "id"]]
    elevate.run_elevated(other, windows=False)
    assert seen[-1] == [
        "/usr/bin/pkexec",
        "sh",
        "-c",
        format_install_commands(elevate._without_sudo(other)),
    ]

    # Near-miss install shape (tampered script): must NOT match the helper shape.
    tampered = _install_command(tmp_path / "s", tmp_path / "t" / "a", "c" * 64)
    tampered[1][3] = "echo pwned; #"  # corrupt the script text (index 3 of argv)
    assert pb.parse_install_command(tampered) is None
    elevate.run_elevated(tampered, windows=False)
    assert seen[-1][1] == "sh"

    # Wrong row-0 group mismatch: must not match.
    mismatch = _install_command(tmp_path / "s", tmp_path / "t" / "a", "c" * 64)
    mismatch[0][-1] = str(tmp_path / "other-dir")
    assert pb.parse_install_command(mismatch) is None

    # Non-pkexec host: unchanged sudo/sh path, zero pkexec helper involvement.
    monkeypatch.setattr(elevate, "pkexec_path", lambda: None)
    elevate.run_elevated([["sudo", "true"]], windows=False)
    assert seen[-1] == ["sh", "-c", "sudo true"]


# ---------------------------------------------------------------------------
# Windows UAC shield prelude (runs strictly before UAC on Windows only)
# ---------------------------------------------------------------------------


def test_windows_uac_prelude_runs_once_before_uac_and_never_off_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[Any, ...]] = []

    monkeypatch.setattr(elevate, "prompt_refusal", lambda **kwargs: None)
    monkeypatch.setattr(elevate, "windows_uac_refusal", lambda: None)

    def fake_msgbox(title: str, body: str, flags: int) -> None:
        events.append(("msgbox", title, body, flags))

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        events.append(("run", list(argv)))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(elevate, "_message_box_w", fake_msgbox)
    monkeypatch.setattr(elevate.subprocess, "run", fake_run)

    # 1. Windows: exactly ONE shield dialog before the elevated subprocess.
    cmd = [["powershell.exe", "-NoProfile", "-Command", "Start-Process -Verb RunAs"]]
    result = elevate.run_elevated(cmd, windows=True)
    assert result.exit_code == 0
    kinds = [e[0] for e in events]
    assert kinds == ["msgbox", "run"], events
    _, title, body, flags = events[0]
    assert flags == 0x00000040
    assert title == "Local Operator — Administrator approval"
    assert "Windows PowerShell" in body and "Microsoft Windows" in body
    assert events[1][1] == cmd[0]

    # 2. Darwin: ZERO MessageBoxW calls.
    events.clear()
    monkeypatch.setattr(elevate.sys, "platform", "darwin")
    elevate.run_elevated([["install", "-m", "0644", "a", "b"]], windows=False)
    assert [e[0] for e in events] == ["run"], events

    # 3. Linux: ZERO MessageBoxW calls (pkexec branch and terminal sudo branch).
    for use_pkexec in (True, False):
        events.clear()
        monkeypatch.setattr(elevate.sys, "platform", "linux")
        monkeypatch.setattr(
            elevate, "pkexec_path", lambda: "/usr/bin/pkexec" if use_pkexec else None
        )
        elevate.run_elevated([["sudo", "true"]], windows=False)
        assert [e[0] for e in events] == ["run"], (use_pkexec, events)


def test_windows_uac_prelude_swallows_dialog_and_catalogue_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launches: list[list[str]] = []
    monkeypatch.setattr(elevate, "prompt_refusal", lambda **kwargs: None)
    monkeypatch.setattr(elevate, "windows_uac_refusal", lambda: None)
    monkeypatch.setattr(
        elevate,
        "_message_box_w",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("user32 unavailable")),
    )
    monkeypatch.setattr(
        elevate.subprocess,
        "run",
        lambda argv, **k: launches.append(list(argv))
        or subprocess.CompletedProcess(argv, 0, "", ""),
    )

    # MessageBoxW raising must not prevent UAC launch.
    result = elevate.run_elevated([["powershell.exe"]], windows=True)
    assert result.exit_code == 0 and launches == [["powershell.exe"]]

    # Also with catalogue rendering raising: fallback to EN strings, still launches.
    seen_titles: list[str] = []
    monkeypatch.setattr(elevate, "_message_box_w", lambda t, b, f: seen_titles.append(t))
    from local_operator.i18n.keys import operator_pairing as pair_copy

    def bad_title() -> Any:
        raise RuntimeError("no catalogue")

    monkeypatch.setattr(pair_copy, "prompt_uac_prelude_title", bad_title)
    elevate.run_elevated([["powershell.exe"]], windows=True)
    assert seen_titles == ["Local Operator — Administrator approval"]
    assert len(launches) == 2
