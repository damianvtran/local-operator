"""The one-line installers: what a checkout can actually check about them.

These are shells, not Python — the behaviour (phases, ETAs, elapsed, the
installed CLI answering) is exercised by running them, which CI's xplat probe
does on a real host. What a unit test can pin is the set of invariants that are
pure text and, when broken, break silently on somebody else's machine.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SH = ROOT / "scripts" / "install.sh"
PS1 = ROOT / "scripts" / "install.ps1"


def test_install_ps1_is_pure_ascii_and_bomless() -> None:
    """Review round 1, R-6: PowerShell 5.1 decodes a BOM-less file as ANSI.

    The header advertises 5.1+, so a `✓` or a `·` in the script printed as
    mojibake on `powershell -File scripts/install.ps1` — the documented
    `irm … | iex` path was fine (the HTTP charset decides that decode), which is
    why nobody saw it. A BOM would also fix 5.1, but it survives into the string
    `iex` receives on the documented path, so ASCII is the form that cannot
    break either route.
    """
    raw = PS1.read_bytes()
    assert raw[:3] != b"\xef\xbb\xbf", "a BOM would be passed on to `iex`"
    offenders = sorted({byte for byte in raw if byte > 0x7F})
    assert offenders == [], f"non-ASCII bytes in install.ps1: {offenders}"


def test_install_sh_passes_posix_sh_syntax_check() -> None:
    """scripts/install.sh must remain strict POSIX sh (dash-compatible)."""
    result = subprocess.run(["sh", "-n", str(SH)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_neither_installer_pins_a_version() -> None:
    """PRs never carry a version/never hard-code one (AGENTS.md, Releases).

    Both scripts install the package by NAME and print whatever version the
    installed CLI reports; a literal version here is how a stale installer
    ships an old build to a new user.
    """
    for path in (SH, PS1):
        text = path.read_text(encoding="ascii" if path is PS1 else "utf-8")
        assert not re.search(r"local-operator==\d", text), path
        assert "LOCAL_OPERATOR_PACKAGE" in text, path


def test_install_sh_states_its_python_requirement_and_reuses_one() -> None:
    """Q1: the uv-absent leg's cost was uv downloading CPython.

    The script must pass a Python it FOUND to `uv tool install` when the machine
    already has a 3.12+, and fall back to uv's managed interpreter when it does
    not — so the ETA line has to say which arm the user is on.
    """
    text = SH.read_text(encoding="utf-8")
    assert "find_python()" in text
    assert '--python "$PYTHON_BIN"' in text
    assert '--python "$PYTHON_VERSION"' in text
    # Both arms announce themselves, so the ETA matches the work.
    assert "Installing Local Operator (using " in text
    assert "uv brings Python" in text


def test_both_installers_carry_rescue_retry_and_install_check() -> None:
    """Both installers must retry once with fresh deps and verify `lop install check`."""
    for path in (SH, PS1):
        text = path.read_text(encoding="ascii" if path is PS1 else "utf-8")
        assert "--reinstall --refresh --no-cache" in text, path
        assert "install check" in text, path


def test_install_sh_retries_step2_and_step3_health_check_with_stub_tools(tmp_path: Path) -> None:
    """Real sh execution against stub uv/lop proves both rescue arms work."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    state = tmp_path / "state"
    state.mkdir()

    stub_uv = bin_dir / "uv"
    stub_uv.write_text(
        f"""#!/bin/sh
set -eu
if [ "$1" = "tool" ] && [ "$2" = "dir" ]; then
    printf '%s\\n' "{bin_dir}"
    exit 0
fi
printf '%s\\n' "$*" >> "{state}/uv_calls.log"
COUNT=$(wc -l < "{state}/uv_calls.log" | tr -d ' ')
if [ "$COUNT" -eq 1 ]; then
    exit 1
fi
exit 0
""",
        encoding="utf-8",
    )
    stub_uv.chmod(0o755)

    stub_lop = bin_dir / "lop"
    stub_lop.write_text(
        f"""#!/bin/sh
set -eu
if [ "${{1:-}}" = "--version" ]; then
    printf '0.117.14\\n'
    exit 0
fi
if [ "${{1:-}}" = "install" ] && [ "${{2:-}}" = "check" ]; then
    if [ "${{3:-}}" = "--help" ]; then
        exit 0
    fi
    printf 'check\\n' >> "{state}/check_calls.log"
    COUNT=$(wc -l < "{state}/check_calls.log" | tr -d ' ')
    if [ "$COUNT" -eq 1 ]; then
        printf 'status: unhealthy\\n'
        exit 1
    fi
    printf 'status: healthy\\n'
    exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    stub_lop.chmod(0o755)

    env = {
        "HOME": str(tmp_path),
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "NO_COLOR": "1",
    }
    result = subprocess.run(
        ["sh", str(SH)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + "\n" + result.stdout
    uv_calls = (state / "uv_calls.log").read_text(encoding="utf-8").splitlines()
    # Call 1: initial install failed -> Call 2: Step 2 rescue succeeded ->
    # Call 3: Step 3 `lop install check` failed once -> rescue reinstall succeeded!
    assert len(uv_calls) == 3, uv_calls
    assert "--reinstall --refresh --no-cache" not in uv_calls[0]
    assert "--reinstall --refresh --no-cache" in uv_calls[1]
    assert "--reinstall --refresh --no-cache" in uv_calls[2]
    check_calls = (state / "check_calls.log").read_text(encoding="utf-8").splitlines()
    assert len(check_calls) == 2


def test_install_sh_rescues_broken_cli_version_startup_with_stub_tools(tmp_path: Path) -> None:
    """When `lop --version` crashes on cached deps, Step 3 rescues once before failing."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    state = tmp_path / "state"
    state.mkdir()

    stub_uv = bin_dir / "uv"
    stub_uv.write_text(
        f"""#!/bin/sh
set -eu
if [ "$1" = "tool" ] && [ "$2" = "dir" ]; then
    printf '%s\\n' "{bin_dir}"
    exit 0
fi
printf '%s\\n' "$*" >> "{state}/uv_calls.log"
exit 0
""",
        encoding="utf-8",
    )
    stub_uv.chmod(0o755)

    stub_lop = bin_dir / "lop"
    stub_lop.write_text(
        f"""#!/bin/sh
set -eu
if [ "${{1:-}}" = "--version" ]; then
    printf 'version\\n' >> "{state}/ver_calls.log"
    COUNT=$(wc -l < "{state}/ver_calls.log" | tr -d ' ')
    if [ "$COUNT" -eq 1 ]; then
        printf 'Traceback (most recent call last):\\n' >&2
        printf 'ImportError: cannot import name ProxyLoggerProvider\\n' >&2
        exit 1
    fi
    printf '0.117.14\\n'
    exit 0
fi
if [ "${{1:-}}" = "install" ] && [ "${{2:-}}" = "check" ]; then
    exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    stub_lop.chmod(0o755)

    env = {
        "HOME": str(tmp_path),
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "NO_COLOR": "1",
    }
    result = subprocess.run(
        ["sh", str(SH)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + "\n" + result.stdout
    uv_calls = (state / "uv_calls.log").read_text(encoding="utf-8").splitlines()
    assert len(uv_calls) == 2, uv_calls
    assert "--reinstall --refresh --no-cache" not in uv_calls[0]
    assert "--reinstall --refresh --no-cache" in uv_calls[1]
    ver_calls = (state / "ver_calls.log").read_text(encoding="utf-8").splitlines()
    assert len(ver_calls) == 2
    assert "0.117.14" in result.stdout


def test_install_sh_preserves_multiline_install_check_diagnostics_on_persistent_failure(
    tmp_path: Path,
) -> None:
    """Persistent `lop install check` failure prints conflict/HTTP 500 lines, not just the hint."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    stub_uv = bin_dir / "uv"
    stub_uv.write_text(
        f"""#!/bin/sh
set -eu
if [ "$1" = "tool" ] && [ "$2" = "dir" ]; then
    printf '%s\\n' "{bin_dir}"
    exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    stub_uv.chmod(0o755)

    stub_lop = bin_dir / "lop"
    stub_lop.write_text(
        """#!/bin/sh
set -eu
if [ "${1:-}" = "--version" ]; then
    printf '0.117.14\\n'
    exit 0
fi
if [ "${1:-}" = "install" ] && [ "${2:-}" = "check" ]; then
    if [ "${3:-}" = "--help" ]; then
        exit 0
    fi
    printf 'status:          unhealthy\\n'
    printf 'dependencies:    1 issue(s)\\n'
    printf '  - local-operator 0.117.14 requires %s\\n' \\
        'opentelemetry-api>=1.28.0,!=1.46.0, but 1.46.0 is installed'
    printf 'server /health:  failed (HTTP 500)\\n'
    printf 'runtime error:   GET /health returned HTTP 500: TypeError: get_logger\\n'
    printf 'run `lop install repair` to reinstall dependencies cleanly\\n'
    exit 1
fi
exit 0
""",
        encoding="utf-8",
    )
    stub_lop.chmod(0o755)

    env = {
        "HOME": str(tmp_path),
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "NO_COLOR": "1",
    }
    result = subprocess.run(
        ["sh", str(SH)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "opentelemetry-api>=1.28.0,!=1.46.0" in result.stderr, result.stderr
    assert "GET /health returned HTTP 500: TypeError: get_logger" in result.stderr, result.stderr
    assert "Install failed: install health check failed" in result.stderr, result.stderr


def test_install_ps1_rescues_version_and_preserves_multiline_check_diagnostics() -> None:
    """Windows twin matches install.sh: rescue `--version` and preserve multi-line diagnostics."""
    text = PS1.read_text(encoding="ascii")
    assert "Write-Diagnostics" in text
    assert "CLI startup check failed; retrying with fresh dependency resolution" in text
    assert "Install health check diagnostics:" in text
    assert "$CheckOut | Select-Object -Last 1" not in text
