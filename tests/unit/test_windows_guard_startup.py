"""Native Windows guard, audit and exec startup checks, also exercised on POSIX."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import stat
import sys
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pytest

from local_operator.guardrails import evidence, provenance
from local_operator.network import audit
from tests.unit.network.test_mentioned_file_read_audit import identity


@pytest.fixture
def no_posix_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only remove flags for the readers: POSIX shutil.rmtree itself needs
    # O_NONBLOCK, including while pytest is cleaning up the fixture.
    flags = {"O_NOFOLLOW", "O_NONBLOCK"}
    portable = SimpleNamespace(**{k: v for k, v in vars(os).items() if k not in flags})
    for module in (provenance, evidence, audit):
        monkeypatch.setattr(module, "os", portable)


def test_cwd_inventory_without_getuid_fails_closed_without_lsof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    portable_os = SimpleNamespace(
        **{key: value for key, value in vars(os).items() if key != "getuid"}
    )
    monkeypatch.setattr(provenance, "os", portable_os)
    monkeypatch.setattr(provenance, "_PROC_ROOT", str(tmp_path / "absent-proc"))
    monkeypatch.setattr(provenance, "_cwd_inventory_cache", None)
    monkeypatch.setattr(provenance, "_cwd_inventory_error", "")
    monkeypatch.setattr(provenance, "_cwd_unreadable", {})

    def no_lsof(*_args, **_kwargs):
        raise AssertionError("lsof must not run without a uid")

    monkeypatch.setattr(provenance, "subprocess", SimpleNamespace(run=no_lsof))
    assert provenance._cwd_entries(fresh=True) is None
    assert "unavailable" in provenance._cwd_inventory_error


def test_operator_brief_requires_real_operator_origin(tmp_path: Path, no_posix_flags: None) -> None:
    session = tmp_path / "sessions" / "child"
    session.mkdir(parents=True)
    origin = session / "origin.json"
    messages = [SimpleNamespace(role="user", text="Check this workspace")]

    def brief() -> provenance.OperatorBrief:
        return provenance.operator_brief(messages, session_id="child", state_root=tmp_path)

    assert [w.text for w in brief().words] == [messages[0].text]
    origin.write_bytes(b'{"origin":"subagent","parent":"parent"}\r\n')
    assert provenance.session_lineage("child", state_root=tmp_path) == (["child", "parent"], False)
    assert not brief().words
    origin.write_bytes(b'{"origin":"subagent"}\x1a')
    assert provenance.read_origin(tmp_path, "child") is None
    origin.unlink()
    origin.mkdir()
    assert not brief().words


@pytest.mark.asyncio
async def test_bash_read_passes_real_guard_checkpoint(
    tmp_path: Path, no_posix_flags: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.harness.loop import AgentLoop, LoopContext, _PlannedCall
    from local_operator.harness.types import LoopConfig, Message, ToolCall, ToolContext
    from local_operator.model.configure import build_model_spec
    from local_operator.tools.builtin import build_bash_tool

    root = tmp_path / "cfg"
    (root / "sessions" / "own").mkdir(parents=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    tc = ToolContext(cwd=str(tmp_path), session_id="own")
    context = LoopContext(messages=[Message.user("Check the directory")], tool_context=tc)
    config = LoopConfig(
        model=build_model_spec("anthropic", "claude-sonnet-4-5"),
        convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
        stream_fn=lambda *_: None,
    )
    args = {"command": "pwd"}
    call = ToolCall(id="c1", name="bash", arguments=args, raw_arguments=json.dumps(args))
    planned = _PlannedCall(call=call, tool=build_bash_tool(), args=args)
    assert await AgentLoop()._guardrail_outcome(planned, context, config) is None


def test_session_directory_links_are_not_operator_sessions(
    tmp_path: Path, no_posix_flags: None
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "sessions" / "alias"
    linked.parent.mkdir()
    if sys.platform == "win32":
        # Junctions work without Developer Mode or privileged symlink creation.
        import _winapi

        _winapi.CreateJunction(str(real), str(linked))
    else:
        linked.symlink_to(real, target_is_directory=True)
    assert provenance.read_origin(tmp_path, "alias") is None
    assert not provenance.session_lineage("alias", state_root=tmp_path)[1]


def test_origin_leaf_links_are_never_treated_as_absent(
    tmp_path: Path, no_posix_flags: None
) -> None:
    session = tmp_path / "sessions" / "child"
    session.mkdir(parents=True)
    target = tmp_path / "outside"
    try:
        (session / "origin.json").symlink_to(target)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:  # ERROR_PRIVILEGE_NOT_HELD
            pytest.skip("File symlinks require Developer Mode or a symlink privilege")
        raise
    assert provenance.read_origin(tmp_path, "child") is None  # dangling, not absent
    target.write_bytes(b"{}")
    assert provenance.read_origin(tmp_path, "child") is None  # linked, not operator-owned
    assert not provenance.session_lineage("child", state_root=tmp_path)[1]


def test_reparse_handle_is_refused_even_when_mode_is_regular(
    tmp_path: Path, no_posix_flags: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "sessions" / "child" / "origin.json"
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b'{"origin":"subagent"}')
    info = marker.stat()
    # Windows fstat on a reparse handle can report a regular mode. Check
    # the rejection independent of the host's symlink creation privilege.
    reparse = SimpleNamespace(
        st_mode=info.st_mode,
        st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
        st_dev=info.st_dev,
        st_ino=info.st_ino,
        st_size=info.st_size,
    )
    monkeypatch.setattr(provenance.os, "fstat", lambda fd: reparse)
    assert provenance.read_origin(tmp_path, "child", strict=True) is None


def test_guard_cache_tag_still_requires_valid_bytes(tmp_path: Path, no_posix_flags: None) -> None:
    cache = tmp_path / ".pytest_cache"
    cache.mkdir()
    tag = cache / "CACHEDIR.TAG"
    tag.write_bytes(provenance._CACHEDIR_TAG_SIGNATURE)
    assert provenance._verified_cache_root(str(tmp_path.resolve()), cache.name)
    tag.write_bytes(b"not a cache")
    assert not provenance._verified_cache_root(str(tmp_path.resolve()), cache.name)


def test_legacy_evidence_reads_regular_markers_and_calls(
    tmp_path: Path, no_posix_flags: None
) -> None:
    session = tmp_path / "sessions" / "child"
    session.mkdir(parents=True)
    (session / "origin.json").write_bytes(b'{"origin":"subagent","parent":"parent"}\n')
    assert evidence._children_index(session.parent) == {"parent": ["child"]}
    transcript = session / "transcript.jsonl"
    call = {"id": "t1", "name": "bash", "arguments": {"command": "pwd"}}
    row = {"type": "message", "payload": {"role": "assistant", "tool_calls": [call]}}
    transcript.write_bytes(json.dumps(row).encode() + b"\r\n")
    assert [c.command for c in evidence.extract(transcript, "child", "parent")] == ["pwd"]
    transcript.unlink()
    transcript.mkdir()
    assert evidence.extract(transcript, "child", "parent") == []


@pytest.mark.parametrize("rotate", [False, True])
def test_mentioned_file_receipt_matches_persisted_bytes(
    tmp_path: Path, no_posix_flags: None, rotate: bool
) -> None:
    with audit.AuditLog(tmp_path) as log:
        if rotate:
            log._max_bytes = 1  # archive the very first row before readback
        expected = identity()
        receipt = log.record_mentioned_file_required(expected)
        assert receipt is not None
        if rotate:
            assert receipt.generation > 0
            archive = log._path.with_name(f"{log._path.name}.{receipt.generation}.gz")
            assert receipt.record == gzip.decompress(archive.read_bytes())
        else:
            assert receipt.record == log._path.read_bytes()
        assert json.loads(receipt.record)["detail"] == expected.detail()


def test_corrupted_audit_readback_is_not_acknowledged(
    tmp_path: Path, no_posix_flags: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    with audit.AuditLog(tmp_path) as log:
        record = log.record

        def truncate(event: audit.AuditEvent) -> None:
            record(event)
            log._path.write_bytes(log._path.read_bytes()[:-1])

        monkeypatch.setattr(log, "record", truncate)
        assert log.record_mentioned_file_required(identity()) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "tools", "flag", "expected"),
    [
        ("off", "bash", None, "off"),
        ("'off'", "bash", None, "off"),
        ("on", "web_search", None, "on"),
        ("auto", "web_search", None, "auto"),
        ("off", "web_search", "on", "on"),
        ("on", "bash", "off", "off"),
        (None, "web_search", None, "off"),
        (None, "bash", None, "auto"),
        ("invalid", "bash", None, "auto"),
    ],
)
async def test_exec_verification_flags_then_config_then_final_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str | None,
    tools: str,
    flag: str | None,
    expected: str,
) -> None:
    from local_operator.agents import AgentRegistry
    from local_operator.config import ConfigManager
    from local_operator.exec_mode import ExecArgs
    from local_operator.exec_startup import apply_startup
    from local_operator.session.session import Session
    from local_operator.session_factory import create_session

    cfg = tmp_path / "cfg"
    cfg.mkdir()
    for key in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    (cfg / "config.yml").write_text(
        f"version: {version('local-operator')}\nvalues:\n  hosting: test\n  model_name: test\n"
        "  completion_verification_effort: high\n  completion_verification_strategy: finisher\n"
        + (f"  completion_verification: {mode}\n" if mode is not None else ""),
        encoding="utf-8",
    )
    args = argparse.Namespace(
        hosting="test", model="test", agent_name=None, agent_id=None, train=False
    )
    session = await create_session(args, ConfigManager(cfg), AgentRegistry(cfg), cwd=str(tmp_path))
    try:
        assert isinstance(session, Session)
        apply_startup(session, ExecArgs(tools=tools, completion_verification=flag), team=None)
        assert session.has_workspace_tools() is (tools == "bash")
        assert session.completion_verification_mode == expected
        assert session.completion_verification_strategy == "finisher"
        assert session.completion_verification_telemetry["effort"] == "high"
    finally:
        await session.dispose()
