"""The ``setting`` tool (wave 4 slice A): the sanctioned agent write path.

The contract this file pins:
* READS go through the registry — `get` returns the row's current value and
  whether it is the default, for any key `/settings` lists.
* WRITES go through ``settings_io.write_setting`` — THE one funnel — so the
  registry's own validation answers (its message verbatim, never a tool-local
  paraphrase), the sub-mapping merge rule holds, and the config-watcher
  notification fires exactly as it does for the TUI page and the HTTP route.
* The tool never raises into the model: unknown keys, refused values and an
  unreadable config all come back as error RESULTS.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.tools import builtin


@pytest.fixture
def config_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated config root the tool's resolver will actually read."""
    home = tmp_path / "config"
    home.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(home))
    monkeypatch.delenv("LOP_LANG", raising=False)
    return home


def _run(args: dict[str, Any]) -> Any:
    tool = builtin.build_setting_tool()
    return asyncio.run(tool.execute("t-set", args, None, None, None))  # type: ignore[operator]


async def _execute(args: dict[str, Any]) -> Any:
    tool = builtin.build_setting_tool()
    return await tool.execute("t-set", args, None, None, None)  # type: ignore[operator]


def _payload(result: Any) -> dict[str, Any]:
    return json.loads(result.content[0].text)


def test_get_reads_a_registry_row(config_home: Path) -> None:
    result = _run({"op": "get", "key": "language"})
    assert result.is_error is False
    assert _payload(result) == {"key": "language", "value": "auto", "is_default": True}


def test_set_writes_through_the_funnel_and_reads_back(config_home: Path) -> None:
    result = _run({"op": "set", "key": "language", "value": "en"})
    assert result.is_error is False
    assert _payload(result) == {"key": "language", "value": "en", "is_default": False}
    # The write is the SAME one every other surface makes: values.language in
    # config.yml, through ConfigManager.set_config_value.
    import yaml

    written = yaml.safe_load((config_home / "config.yml").read_text(encoding="utf-8"))
    assert written["values"]["language"] == "en"


def test_set_refuses_an_out_of_choices_value_with_the_registrys_message(
    config_home: Path,
) -> None:
    """The registry is the only validator: today's language row is shipped-gated
    (`auto`, `en` until a translation wave ships), and the tool surfaces exactly
    the message /settings shows for the same value — never a paraphrase."""
    from local_operator import settings_io

    setting = settings_io.resolve_key("language")
    assert setting is not None
    from local_operator.config import ConfigManager

    with pytest.raises(ValueError) as refusal:
        settings_io.write_setting(ConfigManager(config_home), setting, "xx")
    result = _run({"op": "set", "key": "language", "value": "xx"})
    assert result.is_error is True
    assert result.content[0].text == str(refusal.value)


def test_an_unknown_key_names_how_to_find_keys(config_home: Path) -> None:
    result = _run({"op": "get", "key": "does.not.exist"})
    assert result.is_error is True
    assert "does.not.exist" in result.content[0].text
    assert "lop config list" in result.content[0].text


def test_set_with_an_empty_value_unsets_a_row_that_supports_it(config_home: Path) -> None:
    """The route/CLI clear gesture, mirrored: an empty string DELETES the key
    (`empty_unsets` rows), so it reads as its default again — storing a literal
    "" would report a deliberate choice the user never made."""
    assert _run({"op": "set", "key": "hosting", "value": "example-host"}).is_error is False
    result = _run({"op": "set", "key": "hosting", "value": ""})
    assert result.is_error is False
    assert _payload(result)["is_default"] is True
    import yaml

    written = yaml.safe_load((config_home / "config.yml").read_text(encoding="utf-8"))
    assert "hosting" not in (written.get("values") or {})


def test_a_cascade_key_is_refused_with_the_snapshot_contract_named(config_home: Path) -> None:
    """Cascade keys carry a base-snapshot edit contract the tool has no field
    for: refused EXPLICITLY (with the alternative named) rather than written
    raw, which would accept shapes `_normalize_chains` drops on read — the
    silent divergence the shared funnel exists to prevent. The refusal must not
    touch the file."""
    _run({"op": "set", "key": "language", "value": "en"})
    before = (config_home / "config.yml").read_bytes()
    result = _run(
        {"op": "set", "key": "retry.fallbackChains", "value": {"default": ["zai/glm-5.3"]}}
    )
    assert result.is_error is True
    text = result.content[0].text
    assert "snapshot" in text and "base" in text
    assert (config_home / "config.yml").read_bytes() == before


def test_a_bad_op_is_an_invalid_arguments_error(config_home: Path) -> None:
    result = _run({"op": "reset", "key": "language"})
    assert result.is_error is True


@pytest.mark.asyncio
async def test_the_tool_write_is_unattributed_and_converges_on_disk(config_home: Path) -> None:
    """The approval boundary (CI round 3): the TOOL's write must not reach an
    in-process listener — ``source="local"`` means "the operator", and this
    tool can run in a process that holds a live approval gate — while the file
    still converges for every observer, arriving at the writer's own watcher as
    a DISK change (tighten-only for any live gate)."""
    from local_operator.config_watch import process_watcher

    watcher = process_watcher(config_home)
    watcher.start()
    seen: list[Any] = []
    watcher.subscribe(seen.append)
    try:
        result = await _execute({"op": "set", "key": "language", "value": "en"})
        assert result.is_error is False
        assert seen == []  # no local attribution
        change = watcher.poll_now()
        assert change is not None
        assert change.source == "disk"
        assert change.changed_keys == {"language"}
    finally:
        await watcher.stop()


def test_a_broken_config_is_backed_up_and_the_write_lands_on_defaults(
    config_home: Path,
) -> None:
    """Fresh-process reality, the same one ``lop config edit`` has: constructing
    the manager is what degrades a broken file — it is MOVED to a timestamped
    ``.bad.<ts>`` backup (never deleted) with the loud stderr banner — and the
    write then lands on the fresh defaults. The route's refusal path (409)
    applies to its long-lived manager; the tool mirrors the CLI, and the backup
    is what keeps the user's bytes recoverable."""
    broken = "values: [not, a, mapping\n"
    (config_home / "config.yml").write_text(broken, encoding="utf-8")
    result = _run({"op": "set", "key": "language", "value": "en"})
    assert result.is_error is False
    backups = list(config_home.glob("config.yml.bad.*"))
    assert len(backups) == 1, backups
    assert backups[0].read_text(encoding="utf-8") == broken
    import yaml

    written = yaml.safe_load((config_home / "config.yml").read_text(encoding="utf-8"))
    assert written["values"]["language"] == "en"


# A valid 1x1 PNG lets the store and the image sniffer run unmocked.
_PIXEL = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c626001000000ffff03000006000557bfabd4"
    "0000000049454e44ae426082"
)


def _proposal(digest: str, **changes: Any) -> dict[str, Any]:
    return {
        "op": "propose",
        "key": "desktop.background",
        "value": {"attachment": digest, "target": "both", "opacity": 24, **changes},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "opacity"), [("sidebar", 0), ("chat", 100), ("newChat", 38), ("both", 22)]
)
async def test_background_proposal_is_a_pending_reference_only(
    config_home: Path, target: str, opacity: int
) -> None:
    from local_operator.harness.types import Message, ToolContext
    from local_operator.session.attachments import cache_media
    from local_operator.session.transcript import Transcript

    directory = config_home / "sessions" / "feedface0001"
    transcript = Transcript(directory)
    image = cache_media(
        _PIXEL, "image/png", kind="image", source_url="https://example.invalid/image"
    )
    assert image is not None and image.attachment
    await transcript.append_message(
        Message(role="tool", tool_name="generate_image", content=[image])
    )
    args = _proposal(image.attachment, target=target, opacity=opacity)
    tool = builtin.build_setting_tool()
    assert tool.execute is not None
    assert "propose" in tool.parameters["properties"]["op"]["enum"]
    context = ToolContext(session_dir=str(directory), session_id=directory.name)
    result = await tool.execute("t-bg", args, None, None, context)
    assert not result.is_error, result
    assert _payload(result) == {"status": "pending", "background": args["value"]}
    assert result.details == {"key": args["key"], "background": args["value"]}
    assert result.content[1].model_dump(exclude_defaults=True) == {
        "attachment": image.attachment,
        "content_type": "image/png",
        "kind": "image",
        "size_bytes": len(_PIXEL),
        "width": 1,
        "height": 1,
    }
    assert not (config_home / "config.yml").exists()


@pytest.mark.asyncio
async def test_proposal_cannot_grant_itself_access_to_another_sessions_image(
    config_home: Path,
) -> None:
    from local_operator.harness.types import ToolContext
    from local_operator.session.attachments import AttachmentStore, cache_media

    directory = config_home / "sessions" / "feedface0002"
    directory.mkdir(parents=True)
    context = ToolContext(session_dir=str(directory), session_id=directory.name)
    image = cache_media(_PIXEL, "image/png", kind="image")
    assert image is not None and image.attachment
    args = _proposal(image.attachment)
    journal = directory / "transcript.jsonl"
    # The caller can name ANY digest in arguments, prose or arbitrary metadata.
    # None of these is a trusted image block.
    journal.write_text(
        json.dumps(
            {
                "type": "message",
                "payload": {"role": "assistant", "tool_calls": [{"arguments": args}]},
            }
        )
        + "\n"
    )
    assert (await builtin.execute_setting("p", args, context=context)).is_error
    assert (await builtin.execute_setting("p", args)).is_error
    # Older PNG uploads have no explicit type or mime on disk.
    with journal.open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "type": "message",
                    "payload": {"role": "user", "content": [{"attachment": image.attachment}]},
                }
            )
            + "\n"
        )
    assert not (await builtin.execute_setting("p", args, context=context)).is_error
    AttachmentStore().path_for(image.attachment).write_bytes(b"changed")
    assert (await builtin.execute_setting("p", args, context=context)).is_error
    assert not (config_home / "config.yml").exists()


@pytest.mark.parametrize(
    "bad",
    [
        {"target": "all"},
        {"opacity": True},
        {"opacity": -1},
        {"opacity": 101},
        {"opacity": 3.5},
        {"opacity": "20"},
        {"attachment": "../photo.png"},
        {"attachment": "https://example.invalid/picture.png"},
        {"url": "file:///image"},
    ],
)
def test_background_proposal_rejects_invalid_fields(config_home: Path, bad: dict[str, Any]) -> None:
    result = _run(_proposal("a" * 32, **bad))
    assert result.is_error
    assert "invalid arguments" in result.content[0].text.lower()
    assert not (config_home / "config.yml").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "change"),
    [
        ("sidebar", {"opacity": 0}),
        ("chat", {"opacity": 100}),
        ("both", {"delta": -100}),
        ("newChat", {"delta": 100}),
        ("both", {"reset": True}),
    ],
)
async def test_visibility_is_pending_without_media(
    config_home: Path, target: str, change: dict[str, Any]
) -> None:
    from local_operator.harness.types import ToolContext

    value = {"mode": "visibility", "target": target, **change}
    args = {"op": "propose", "key": "desktop.background", "value": value}
    tool = builtin.build_setting_tool()
    assert tool.execute is not None
    context = ToolContext(session_dir=str(config_home), session_id="feedface0001")
    result = await tool.execute("t-vis", args, None, None, context)
    assert not result.is_error
    assert len(result.content) == 1
    assert _payload(result) == {"status": "pending", "background": value}
    assert result.details == {"key": args["key"], "background": value}
    assert not (config_home / "config.yml").exists()


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"reset": False},
        {"reset": 1},
        {"delta": True},
        {"delta": -101},
        {"delta": 101},
        {"delta": 2.5},
        {"opacity": "0"},
        {"opacity": -1},
        {"opacity": 101},
        {"opacity": 30, "delta": 2},
        {"reset": True, "opacity": None},
        {"delta": 2, "attachment": "a" * 32},
        {"reset": True, "target": "all"},
        {"reset": True, "mode": "other"},
        {"reset": True, "extra": 1},
    ],
)
def test_visibility_rejects_ambiguous_or_invalid_adjustments(
    config_home: Path, change: dict[str, Any]
) -> None:
    value = {"mode": "visibility", "target": "both", **change}
    result = _run({"op": "propose", "key": "desktop.background", "value": value})
    assert result.is_error and "invalid arguments" in result.content[0].text.lower()
    assert not (config_home / "config.yml").exists()


def test_proposals_and_registry_writes_are_disjoint(config_home: Path) -> None:
    assert _run({"op": "propose", "key": "language", "value": "en"}).is_error
    assert _run({**_proposal("a" * 32), "op": "set"}).is_error
    assert not (config_home / "config.yml").exists()
