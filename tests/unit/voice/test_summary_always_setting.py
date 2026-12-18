"""``voice.summary_always``: the registry row, its disk reader, and the gate facts.

The setting decides whether a real user prompt earns the lighter spoken-summary
note (``voice/summary_note.py``; docs/design/voice-spoken-summary.md). Default
OFF is today's behaviour byte for byte; the reader is per-prompt from disk so a
settings edit in another process applies from the next prompt.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from local_operator import settings_io
from local_operator.voice import summary_note


def _write_values(root: Path, values: dict[str, object]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yml").write_text(yaml.safe_dump({"values": values}), encoding="utf-8")


def test_registry_row_shape_label_help_and_placement() -> None:
    setting = settings_io.BY_KEY["voice.summary_always"]
    assert setting.kind is settings_io.Kind.BOOL
    assert setting.default is False
    assert setting.section == "voice"
    assert setting.path == ("voice", "summary_always")
    assert str(setting.label) == "Always add a spoken summary"
    assert str(setting.help) == (
        "Longer replies end with a short summary you can play, even with voice off. "
        "Adds a little to each reply; playing uses speech credit."
    )
    keys = [s.key for s in settings_io.settings_for("voice")]
    assert keys.index("voice.summary_always") == keys.index("voice.max_spoken_chars") + 1


def test_config_round_trip_through_the_disk_reader(tmp_path: Path) -> None:
    setting = settings_io.BY_KEY["voice.summary_always"]
    assert summary_note.summary_always_enabled(tmp_path) is False  # nothing written

    from local_operator.config import ConfigManager

    root = tmp_path / "config"
    settings_io.write_setting(ConfigManager(root), setting, True)
    assert summary_note.summary_always_enabled(root) is True
    settings_io.write_setting(ConfigManager(root), setting, False)
    assert summary_note.summary_always_enabled(root) is False


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (True, True),
        (False, False),
        ("true", True),
        ("yes", True),
        ("false", False),
        ("off", False),
        ("garbage", False),
        (1, True),
        (0, False),
        (None, False),
    ],
)
def test_a_hand_edited_value_reads_one_way(tmp_path: Path, raw: object, expected: bool) -> None:
    _write_values(tmp_path, {"voice": {"summary_always": raw}})
    assert summary_note.summary_always_enabled(tmp_path) is expected


def test_a_broken_config_reads_off(tmp_path: Path) -> None:
    (tmp_path / "config.yml").write_text("values: [unclosed", encoding="utf-8")
    assert summary_note.summary_always_enabled(tmp_path) is False


def test_default_matches_the_registry() -> None:
    assert settings_io.BY_KEY["voice.summary_always"].default is (
        summary_note.DEFAULT_SUMMARY_ALWAYS
    )
