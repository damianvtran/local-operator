"""Unit guards for `tests.e2e.harness.build_session` workspace isolation."""

from __future__ import annotations

import os
from pathlib import Path

from tests.e2e.harness import ScriptedStream, build_session


def test_build_session_defaults_cwd_to_session_directory_not_process_cwd(tmp_path: Path) -> None:
    """Omitting `cwd` isolates both `Session._cwd` and `VariableStore` to `directory`."""
    directory = tmp_path / "sessions" / "isolated"
    directory.mkdir(parents=True)
    (directory / ".local-operator.env").write_text(
        "E2E_HARNESS_MARKER=from-session-dir\n", encoding="utf-8"
    )
    session = build_session(directory, ScriptedStream([]))
    try:
        assert session._cwd == str(directory)
        assert session._cwd not in (".", os.getcwd())
        assert session.variables is not None
        assert session.variables._cwd == str(directory)
        assert session.variables.read("E2E_HARNESS_MARKER") == "from-session-dir"
    finally:
        session._transcript.close()


def test_build_session_honors_explicit_cwd_for_session_and_variables(tmp_path: Path) -> None:
    """Passing explicit `cwd` wires both `Session._cwd` and `VariableStore` to it."""
    directory = tmp_path / "sessions" / "explicit"
    directory.mkdir(parents=True)
    (directory / ".local-operator.env").write_text(
        "E2E_HARNESS_MARKER=from-session-dir\n", encoding="utf-8"
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".local-operator.env").write_text(
        "E2E_HARNESS_MARKER=from-workspace\n", encoding="utf-8"
    )
    session = build_session(directory, ScriptedStream([]), cwd=workspace)
    try:
        assert session._cwd == str(workspace)
        assert session.variables is not None
        assert session.variables._cwd == str(workspace)
        assert session.variables.read("E2E_HARNESS_MARKER") == "from-workspace"
    finally:
        session._transcript.close()
