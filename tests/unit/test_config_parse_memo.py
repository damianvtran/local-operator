"""``config.yml`` is parsed once per version of the file, and never served stale.

WHY THESE TESTS EXIST. A runtime child builds five ``ConfigManager``s before it
can publish its record, and each one used to re-parse ``config.yml`` with the
pure-Python YAML scanner and re-read the package METADATA twice: 185 + ~80 ms of
the ~440 ms CPU a session construction costs, on a host where one CPU
millisecond is 10-17 ms of wall time (see ``config._parse_config_stream``).

The memo is only acceptable with its invalidation story, so most of this file
pins the story rather than the saving: every way the file can change on disk —
the product's own atomic write, an in-place rewrite of the same size, a
deletion — must be seen by the very next manager. The saving is pinned
structurally (a parse COUNT), never by a timer (AGENTS.md "Timing, flakes").
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

import local_operator.config as config_mod
from local_operator.config import ConfigManager
from local_operator.tools import shell_env


@pytest.fixture(autouse=True)
def _fresh_memo(monkeypatch: pytest.MonkeyPatch) -> None:
    # Per-test memo: a key from another test's temp file must never answer here.
    monkeypatch.setattr(config_mod, "_PARSED", {}, raising=False)


@pytest.fixture
def parses(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Count real YAML parses of any stream, through the module's own ``yaml``."""
    seen: list[str] = []
    real = yaml.load

    def counting(stream, Loader):  # type: ignore[no-untyped-def]
        seen.append(getattr(stream, "name", "?"))
        return real(stream, Loader=Loader)

    monkeypatch.setattr(config_mod.yaml, "load", counting)
    return seen


def _seed(directory: Path, **values: object) -> ConfigManager:
    manager = ConfigManager(directory)
    manager.update_config(dict(values))
    return manager


def test_repeat_managers_parse_the_file_once(tmp_path: Path, parses: list[str]) -> None:
    _seed(tmp_path, hosting="test", model_name="m1")
    parses.clear()
    for _ in range(5):
        assert ConfigManager(tmp_path).get_config_value("model_name") == "m1"
    # Five managers, one parse: the construction path's five managers now cost
    # one scan instead of five. On origin/main this is 5.
    assert len(parses) == 1


def test_an_atomic_write_by_another_manager_is_seen(tmp_path: Path, parses: list[str]) -> None:
    _seed(tmp_path, hosting="test", model_name="m1")
    assert ConfigManager(tmp_path).get_config_value("model_name") == "m1"
    # The product's own writer: temp file + os.replace -> a new inode.
    ConfigManager(tmp_path).set_config_value("model_name", "m2")
    assert ConfigManager(tmp_path).get_config_value("model_name") == "m2"


def test_an_in_place_same_size_rewrite_is_seen(tmp_path: Path) -> None:
    """The case an mtime-second or size-only key would miss: same inode, same
    length, rewritten in place. ``mtime_ns``/``ctime_ns`` must carry it."""
    _seed(tmp_path, hosting="test", model_name="aaaa")
    path = tmp_path / "config.yml"
    assert ConfigManager(tmp_path).get_config_value("model_name") == "aaaa"
    before = os.stat(path)
    text = path.read_text(encoding="utf-8")
    assert text.count("aaaa") == 1
    with open(path, "r+", encoding="utf-8") as handle:  # same inode, same size
        handle.write(text.replace("aaaa", "bbbb"))
    after = os.stat(path)
    assert (after.st_ino, after.st_size) == (before.st_ino, before.st_size)
    assert ConfigManager(tmp_path).get_config_value("model_name") == "bbbb"


def test_a_rewrite_with_mtime_forged_back_is_still_seen(tmp_path: Path) -> None:
    """``os.utime`` can put mtime back; nothing can put ctime back. The key holds
    both, so even a writer that restores the old mtime is not served stale."""
    _seed(tmp_path, hosting="test", model_name="aaaa")
    path = tmp_path / "config.yml"
    assert ConfigManager(tmp_path).get_config_value("model_name") == "aaaa"
    before = os.stat(path)
    text = path.read_text(encoding="utf-8")
    with open(path, "r+", encoding="utf-8") as handle:
        handle.write(text.replace("aaaa", "cccc"))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert os.stat(path).st_mtime_ns == before.st_mtime_ns
    assert ConfigManager(tmp_path).get_config_value("model_name") == "cccc"


def test_managers_never_share_the_cached_dict(tmp_path: Path) -> None:
    _seed(tmp_path, hosting="test", model_name="m1")
    first = ConfigManager(tmp_path)
    first.config.set_value("model_name", "mutated-in-memory")
    first.config.values.setdefault("providers", {})["x"] = 1
    second = ConfigManager(tmp_path)
    assert second.get_config_value("model_name") == "m1"
    assert "x" not in (second.get_config_value("providers") or {})


def test_a_bad_file_is_not_cached_and_its_replacement_is_read(tmp_path: Path) -> None:
    path = tmp_path / "config.yml"
    path.write_text("values: [unclosed\n", encoding="utf-8")
    ConfigManager(tmp_path)  # moves it aside, falls back to defaults
    assert not path.exists()
    _seed(tmp_path, hosting="test", model_name="after-bad")
    assert ConfigManager(tmp_path).get_config_value("model_name") == "after-bad"


def test_a_deleted_file_reads_as_defaults(tmp_path: Path) -> None:
    _seed(tmp_path, hosting="test", model_name="m1")
    assert ConfigManager(tmp_path).get_config_value("model_name") == "m1"
    (tmp_path / "config.yml").unlink()
    assert ConfigManager(tmp_path).get_config_value("model_name") != "m1"


def test_the_package_version_is_resolved_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake(name: str) -> str:
        calls.append(name)
        return "9.9.9"

    monkeypatch.setattr(config_mod, "version", fake)
    monkeypatch.setattr(config_mod, "_PACKAGE_VERSION", None)
    assert [config_mod._package_version() for _ in range(4)] == ["9.9.9"] * 4
    assert calls == ["local-operator"]


def test_a_patched_resolver_is_honoured_over_an_earlier_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests patch ``local_operator.config.version``; the cache must not answer
    them with a value some earlier caller resolved through the real one."""
    config_mod._package_version()  # prime with the real resolver
    monkeypatch.setattr(config_mod, "version", lambda _name: "0.0.1-patched")
    assert config_mod._package_version() == "0.0.1-patched"


# ---------------------------------------------------------------------------
# The readability probe shares the memo (audit 2026-12-23, F1)
# ---------------------------------------------------------------------------
#
# ``_config_file_is_unreadable`` is what the guardrail checkpoint calls on
# every tool call and the bash readers call four times per call. It used to
# re-read the file and run ``yaml.safe_load`` (the pure-Python scanner) each
# time — ~7-8 ms of event-loop CPU on a seeded config. These pin that it now
# rides the same stat-memoised parse as ``ConfigManager`` while keeping the
# exact fail-closed answer matrix.


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("", False),  # empty says nothing: readable, no policy to lose
        ("null\n", False),  # YAML null is the same "nothing"
        ("values:\n  hosting: test\n", False),  # a mapping is readable
        ("- a\n- b\n", True),  # a list is not a config mapping
        ("just a scalar\n", True),  # nor is a scalar
        ("values: [unclosed\n", True),  # malformed YAML
    ],
)
def test_the_readability_probe_keeps_its_answer_for_every_shape(
    tmp_path: Path, content: str, expected: bool
) -> None:
    path = tmp_path / "config.yml"
    path.write_text(content, encoding="utf-8")
    assert shell_env._config_file_is_unreadable(path) is expected


def test_the_readability_probe_treats_missing_and_binary_as_before(tmp_path: Path) -> None:
    assert shell_env._config_file_is_unreadable(tmp_path / "absent.yml") is False
    binary = tmp_path / "binary.yml"
    binary.write_bytes(b"\xff\xfe\x00\x01")
    assert shell_env._config_file_is_unreadable(binary) is True


def test_the_readability_probe_reads_through_the_parse_memo_and_sees_edits(
    tmp_path: Path, parses: list[str]
) -> None:
    """Repeated probes parse once; every edit is still observed on the next call.

    The probe runs per tool call, so a per-call parse is the cost this removes;
    a stale memo would be worse than the cost, so the same test pins that the
    memo's fstat key still invalidates on an in-place rewrite and that a
    malformed file is never cached.
    """
    path = tmp_path / "config.yml"
    path.write_text("values:\n  hosting: m1\n", encoding="utf-8")
    assert shell_env._config_file_is_unreadable(path) is False
    assert len(parses) == 1
    # ConfigManager shares the memo the probe just filled.
    assert ConfigManager(tmp_path).get_config_value("hosting") == "m1"
    for _ in range(5):
        assert shell_env._config_file_is_unreadable(path) is False
    assert len(parses) == 1, "repeated readability probes re-parsed config.yml"

    # Same inode, same size, rewritten in place: the next call must see it.
    text = path.read_text(encoding="utf-8")
    with open(path, "r+", encoding="utf-8") as handle:
        handle.write(text.replace("m1", "m2"))
    assert shell_env._config_file_is_unreadable(path) is False
    assert len(parses) == 2

    # A malformed replacement is unreadable, is not cached, and its repair is
    # seen on the next call.
    path.write_text("values: [broken\n", encoding="utf-8")
    assert shell_env._config_file_is_unreadable(path) is True
    assert len(parses) == 3
    path.write_text("values:\n  hosting: m3\n", encoding="utf-8")
    assert shell_env._config_file_is_unreadable(path) is False
    assert len(parses) == 4


def test_a_bash_call_reader_sequence_parses_the_config_once(
    tmp_path: Path, parses: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guardrail + bash readers share one parse, and a repeat parses none.

    Four callers used to run four uncached pure-Python YAML parses per bash
    call (the guardrail checkpoint's ``read_settings`` plus the three bash
    readers) on top of the memoised ``ConfigManager``. With the probe on the
    memo the whole sequence is one parse, and an unchanged repeat is zero.
    """
    from local_operator.guardrails.check import read_settings
    from local_operator.tools import builtin

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "config.yml").write_text("values: {}\n", encoding="utf-8")

    def one_bash_calls_readers() -> None:
        read_settings()
        builtin._search_interception_config()
        builtin._query_budget_config()
        builtin._auto_background_seconds()

    one_bash_calls_readers()
    assert len(parses) == 1
    one_bash_calls_readers()
    assert len(parses) == 1, "an unchanged config was parsed again by the readers"
