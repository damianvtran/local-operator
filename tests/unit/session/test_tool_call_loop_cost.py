"""Per-tool-call work that must not hold, or crawl on, the session's event loop."""

from __future__ import annotations

import importlib
import os
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from local_operator import session_factory, variables
from local_operator.guard import work_runtime
from local_operator.session import file_provenance
from local_operator.session.transcript import Transcript


def _skill(root: Path, name: str) -> None:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(f"---\nname: {name}\ndescription: d\n---\nbody\n")


@pytest.mark.asyncio
async def test_the_skill_tree_is_walked_once_per_model_call_and_never_on_the_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.skills import discovery

    root = tmp_path / "skills"
    _skill(root, "first")
    hooks = session_factory._KnowledgeHooks()
    hooks.skill_roots = [root]
    provider = session_factory._make_system_blocks_provider(
        [], Transcript(tmp_path / "session"), hooks
    )
    await provider()
    walkers: list[threading.Thread] = []
    real = discovery.roots_fingerprint

    def recording(*args: Any, **kwargs: Any) -> Any:
        walkers.append(threading.current_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(discovery, "roots_fingerprint", recording)
    await provider()
    assert len(walkers) == 1, "one render walked the tree more than once"
    assert threading.current_thread() not in walkers
    # The walk still does its job: a skill installed mid-conversation is noticed.
    before = hooks.knowledge_fingerprint
    _skill(root, "second")
    await provider()
    assert before is not None and hooks.knowledge_fingerprint != before


def test_a_guard_buffer_key_resolves_its_root_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cfg"
    root.mkdir()
    expected = (str(root.resolve()), "s")
    assert work_runtime._buffer_key(root, "s") == expected
    resolved: list[Path] = []
    real = Path.resolve

    def counting(self: Path, *args: Any, **kwargs: Any) -> Path:
        resolved.append(self)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", counting)
    assert work_runtime._buffer_key(str(root), "s") == expected
    assert resolved == []
    # A relative root is a different directory after a chdir.
    keys = []
    for name in ("one", "two"):
        (tmp_path / name / "cfg").mkdir(parents=True)
        monkeypatch.chdir(tmp_path / name)
        keys.append(work_runtime._buffer_key("cfg", "s"))
    assert keys[0] != keys[1]


def test_a_discard_reaches_buffers_filed_under_the_pinned_root(tmp_path: Path) -> None:
    """A link above the config root repointed mid-session: a revoke must still
    find what this process has buffered since."""
    for name in ("one", "two"):
        (tmp_path / name / "cfg").mkdir(parents=True)
    link = tmp_path / "link"
    try:
        link.symlink_to(tmp_path / "one", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    root = link / "cfg"
    work_runtime.set_session_team(root, "s", "team")
    link.unlink()
    link.symlink_to(tmp_path / "two", target_is_directory=True)
    work_runtime.set_session_team(root, "s", "team")
    try:
        work_runtime.discard_all_buffers(root)
        assert work_runtime._buffer_key(root, "s") not in work_runtime._SESSION_TEAMS
    finally:
        work_runtime.clear_session_team(root, "s")


@pytest.mark.skipif(sys.platform == "win32", reason="the no-follow walk is POSIX")
def test_a_directory_identity_takes_one_walk_and_refuses_every_link(tmp_path: Path) -> None:
    # ``_directory_identity`` imports these lazily, and an import opens files: the
    # count below would depend on which test ran first in this process.
    importlib.import_module("local_operator.network.files")
    importlib.import_module("local_operator.network.sync")
    base = tmp_path.resolve()
    real = base / "real" / "deep"
    real.mkdir(parents=True)
    info = os.stat(real)
    events: list[str] = []
    armed = [True]

    def audit(event: str, _args: Any) -> None:
        if armed[0] and event in ("open", "os.mkdir"):
            events.append(event)

    sys.addaudithook(audit)
    try:
        assert file_provenance._directory_identity(real) == [info.st_dev, info.st_ino]
    finally:
        armed[0] = False
    assert events.count("os.mkdir") == 0
    assert len(events) <= len(real.parts), "more than one walk"
    (base / "leaf").symlink_to(real)
    (base / "above").symlink_to(base / "real")
    (base / "file").write_text("x")
    for refused in (base / "leaf", base / "above" / "deep", base / "file"):
        assert file_provenance._walked_identity(refused) is None
        with pytest.raises(Exception):  # noqa: B017 — the scoped helper's own refusal type
            file_provenance._directory_identity(refused)


def test_neutralising_a_result_replaces_exactly_the_control_points() -> None:
    first = chr(variables._IDENTIFIER_PLACEHOLDER_FIRST)
    last = chr(variables._IDENTIFIER_PLACEHOLDER_LAST)
    outside = chr(variables._IDENTIFIER_PLACEHOLDER_FIRST - 1) + chr(
        variables._IDENTIFIER_PLACEHOLDER_LAST + 1
    )
    marked = f"a{variables.IDENTIFIER_SPAN_OPEN}b{variables.IDENTIFIER_SPAN_CLOSE}{first}{last}"
    assert variables._neutralize_identifier_chars(marked + outside + "é\n") == (
        "a\ufffdb\ufffd\ufffd\ufffd" + outside + "é\n"
    )
