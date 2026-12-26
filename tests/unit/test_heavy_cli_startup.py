"""``lop services heavy`` stays small, because it stays resident.

A queued or running heavy job keeps its ``lop`` process for hours and the queue
is often twenty deep, so a module its start-up loads is paid for twenty times. On
2026-12-23 twenty-one of them held 3.4 GB: every one had validated the whole
projects store and imported the guard, provider and settings stacks. Nothing
failed, so these tests pin the MODULE LIST of a real run. Megabytes and seconds
depend on the host and are left to the change that measured them.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from local_operator import cli, heavy_parse

REPO = Path(__file__).resolve().parents[2]
COS = "439818272d84"
WORKER = "4e92693767fa"

# Runs the console-script entry point itself, then reports what it loaded.
_PROBE = """
import json, sys
from local_operator.cli import main
sys.argv[0] = "lop"
code = main()
print(json.dumps({"code": code, "modules": sorted(sys.modules)}))
"""

#: Module -> why its return would matter. ``network.cli`` and ``update`` stand for
#: the full parser: every command's registration is loaded, or none is.
_HEAVY = {
    "pydantic": "the store models and the settings registry",
    "httpx": "the provider clients",
    "cryptography": "the provider clients",
    "local_operator.projects": "every project row, validated and held",
    "local_operator.settings_io": "the settings registry",
    "local_operator.guardrails.check": "the guard and, through it, skills and providers",
    "local_operator.skills": "reached through the guard package",
    "local_operator.services": "the serve registry",
    "local_operator.network.cli": "the full parser",
    "local_operator.update": "the full parser",
}


def _store(root: Path) -> None:
    """A chief of staff and the row shapes her migration leaves at schema 1."""
    (root / "aida").mkdir(parents=True)
    (root / "aida" / "state.json").write_text(json.dumps({"session_id": COS}))
    (root / "projects").mkdir()
    rows: list[dict[str, Any]] = [
        {"schema": 1, "sessions": [COS]},
        {"schema": 1, "sessions": [COS, WORKER], "owner": "Aida"},
        {"schema": 1, "sessions": [WORKER]},
        {"schema": 2, "sessions": [WORKER], "coordination_sessions": [COS]},
    ]
    for index, row in enumerate(rows):
        row |= {"id": f"0a000000000{index}", "name": f"row-{index}", "status": "active"}
        row |= {"created_at": 1.0, "updated_at": 1.0}
        (root / "projects" / f"{row['id']}.json").write_text(json.dumps(row))


@pytest.mark.parametrize(
    ("argv", "code"),
    [
        (["run", "--", sys.executable, "-c", "raise SystemExit(7)"], 7),
        (["wait", "--timeout", "5"], 0),
        (["status"], 0),
    ],
    ids=["run", "wait", "status"],
)
def test_a_heavy_command_loads_none_of_the_heavy_modules(
    argv: list[str], code: int, tmp_path: Path
) -> None:
    config = tmp_path / ".local-operator"
    _store(config)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LOCAL_OPERATOR_", "LOP_"))}
    env |= {
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "LOCAL_OPERATOR_CONFIG_DIR": str(config),
        # An agent's shell sets this, and it is what makes the lease look up the
        # session's owner through the guard package.
        "LOCAL_OPERATOR_SESSION_ID": WORKER,
        "PYTHONPATH": str(REPO),
    }
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, "services", "heavy", *argv],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["code"] == code, proc.stderr[-3000:]
    loaded = {
        name: why
        for name, why in _HEAVY.items()
        if any(module == name or module.startswith(name + ".") for module in report["modules"])
    }
    assert not loaded, f"back in the resident heavy command: {loaded}"


_PARSED = [
    ["status"],
    ["wait", "--timeout", "5"],
    ["first", "123", "incident"],
    ["run", "--timeout", "9", "--require-scope", "--first", "incident", "--", "make", "-j4"],
    ["run", "pytest", "--help", "--timeout", "3"],
    ["run", "--debug", "--agent", "x", "--", "true"],
    ["run"],
]


def _quick(argv: list[str]) -> argparse.Namespace | None:
    parsed = heavy_parse.parse_quick(
        argv, cli._common_parser, cli._add_services_heavy_parser, cli._add_serve_parser
    )
    return parsed[1] if parsed is not None else None


@pytest.mark.parametrize(
    "argv",
    [
        ["serve"],
        ["serve", "--host", "::1", "--port", "0", "--listener-fd", "7"],
        ["serve", "--desktop-idle-update-fd", "4", "--debug"],
        ["serve", "--reload"],
        ["serve", "--install-service"],
    ],
    ids=" ".join,
)
def test_serve_restarts_skip_unrelated_commands(
    argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reload must parse exactly as before without rebuilding every command."""
    expected = cli.build_cli_parser().parse_args(argv)
    monkeypatch.setattr(cli, "build_cli_parser", lambda: pytest.fail("rebuilt the full parser"))
    assert vars(cli._parse_argv(argv)[1]) == vars(expected)


@pytest.mark.parametrize("tail", _PARSED, ids=" ".join)
def test_the_short_parse_reads_a_heavy_command_as_the_full_parser_does(tail: list[str]) -> None:
    argv = ["services", "heavy", *tail]
    quick = _quick(argv)
    assert quick is not None
    full = vars(cli.build_cli_parser().parse_args(argv))
    # The whole namespace matches, including the full parser's top-level flags.
    assert vars(quick) == full
    assert {"subcommand", "services_command", "heavy_command", "debug"} <= set(vars(quick))


@pytest.mark.parametrize(
    "argv",
    [
        ["services", "heavy", "wait", "--time", "5"],
        ["services", "heavy", "run", "--re", "--", "true"],
        ["services", "heavy", "run", "--run", "60", "--", "true"],
        ["services", "heavy", "run", "--ru", "60", "--", "true"],
    ],
    ids=" ".join,
)
def test_the_short_parse_declines_options_it_would_read_by_abbreviation(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """A prefix is resolved within ONE parser: ``--re`` is unambiguous for the
    short parser's ``--require-scope`` but also matches ``--resume`` in the
    full parser, which alone can judge it (``--run`` is ``--run-in`` there)."""
    assert _quick(argv) is None
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "argv",
    [
        ["serve", "--help"],
        ["serve", "--port", "invalid"],
        ["serve", "--re"],
        ["serve", "--model", "mock"],
        ["--debug", "serve"],
        ["services", "heavy"],
        ["services", "heavy", "--help"],
        ["services", "heavy", "run", "--help"],
        ["services", "heavy", "zzz"],
        ["services", "heavy", "status", "--bogus"],
        ["services", "heavy", "run", "--timeout", "-3", "--", "true"],
        ["--debug", "services", "heavy", "status"],
        ["services", "status"],
        [],
    ],
    ids=" ".join,
)
def test_the_short_parse_leaves_everything_else_to_the_full_parser(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """It answers "parsed" or nothing: help and errors keep their one source."""
    assert _quick(argv) is None
    assert capsys.readouterr() == ("", "")


def test_the_lazy_guardrails_and_aida_exports_still_resolve() -> None:
    from local_operator import aida, guardrails
    from local_operator.aida import bootstrap, state
    from local_operator.guardrails import check

    assert guardrails.check_tool_call is check.check_tool_call
    assert guardrails.GuardOutcome is check.GuardOutcome
    assert aida.ensure_session is bootstrap.ensure_session
    assert aida.SESSION_TITLE == bootstrap.SESSION_TITLE
    assert aida.ENV_DISABLE == state.ENV_DISABLE
    assert aida.state is state
    for package in (aida, guardrails):
        with pytest.raises(AttributeError):
            getattr(package, "not_an_export")
