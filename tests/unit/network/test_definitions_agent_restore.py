"""Reverting an agent that a mirror update replaced puts the WHOLE row back.

WHY THESE CELLS EXIST: the mirror replaces the provider and the sampling settings along
with the text, and ``agent op=revert`` restored only what an account save touches. The
model came back without its provider, a pair neither device had, and the receipt said
the agent was back to its earlier state.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.agents import AgentRegistry
from local_operator.harness.types import ProposedProfileWrite, ToolContext
from local_operator.network import definitions, mirror_authority
from local_operator.tools import agent_tool
from tests.unit.network.test_definitions import _edit_fields

HEAD = "d_" + "a" * 32
NAME = "coder"
HEADS = {"hosting": "openai", "model": "gpt-x", "temperature": 0.1, "seed": 7}
NODES = {"hosting": "anthropic", "model": "claude-y", "temperature": 0.9, "top_p": 0.5}


def _row(root: Path) -> dict[str, Any]:
    # Not ``local_bundle``: that lists only what this device would send, not its mirrors.
    [row] = [r for r in definitions._read_agents(root) if r["name"] == NAME]  # noqa: SLF001
    return row


def _sync(head: Path, node: Path) -> dict[str, Any]:
    bundle = {**definitions.local_bundle(head), definitions.AUTHORITY_KEY: "k_op"}
    return definitions.apply_bundle(node, bundle, origin_device=HEAD)


@pytest.fixture
def replaced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any], str]:
    """``(node, its row before, backup id)`` after the operator's version replaced it."""
    monkeypatch.setattr(
        mirror_authority,
        "_resolve",
        lambda root: mirror_authority.Authority(key_id="k_op", signs=Path(root).name == "head"),
    )
    mirror_authority.reset_cache()
    head, node = tmp_path / "head", tmp_path / "node"
    head.mkdir()
    node.mkdir()
    agents = AgentRegistry(head)
    row_id = agents.create_agent(_edit_fields(name=NAME, description="d", **HEADS)).id
    agents.set_agent_system_prompt(row_id, "one")
    _sync(head, node)
    here = AgentRegistry(node)
    # A whole-row save, so the seed the head set is really unset here.
    here.save_agent(here.get_agent(row_id).model_copy(update={**NODES, "seed": None}))
    here.set_agent_system_prompt(row_id, "changed on the node")
    before = _row(node)
    AgentRegistry(head).set_agent_system_prompt(row_id, "two")
    [kept] = _sync(head, node)["superseded"]
    assert _row(node)["fields"]["hosting"] == "openai"
    return node, before, kept["backup_id"]


def _revert(node: Path, backup_id: str, answer: Any = "owner-prompt:test") -> tuple[Any, list[Any]]:
    asked: list[Any] = []

    async def decide(intent: Any) -> Any:
        asked.append(intent)
        return answer

    context = ToolContext(
        agent_registry=AgentRegistry(node),
        session_dir=str(node / "sessions" / "elsewhere"),
        authorize_durable_write=decide,
    )
    return asyncio.run(agent_tool._op_revert(context, "call-r", backup_id)), asked


def _said(result: Any) -> str:
    return "".join(part.text for part in result.content)


def test_every_replaced_field_comes_back(replaced: tuple[Path, dict[str, Any], str]) -> None:
    node, before, backup_id = replaced
    result, [asked] = _revert(node, backup_id)
    assert not result.is_error, result.content
    assert _row(node) == before
    assert "Not restored" not in _said(result)
    # The person is shown them before saying yes, and the receipt lists them after.
    assert "provider: openai -> anthropic" in asked.summary
    assert {"hosting", "temperature", "top_p", "seed"} <= set(result.details["fields"])


def test_a_field_the_backup_does_not_hold_is_named(
    replaced: tuple[Path, dict[str, Any], str],
) -> None:
    node, before, backup_id = replaced
    path = node / "network" / "profile-backups" / f"{backup_id}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["row"]["hosting"], record["row"]["top_p"]
    path.write_text(json.dumps(record), encoding="utf-8")

    result, _asked = _revert(node, backup_id)
    assert "Not restored: provider, top_p; they keep their current values." in _said(result)
    row = _row(node)["fields"]
    assert (row["hosting"], row["temperature"]) == ("openai", before["fields"]["temperature"])


def test_a_filed_proposal_names_what_it_cannot_carry(
    replaced: tuple[Path, dict[str, Any], str],
) -> None:
    """It is the signed image alone, so it must not claim the provider came back."""
    node, _before, backup_id = replaced

    async def file(intent: Any) -> Any:
        return ProposedProfileWrite(
            proposal_id="p-1",
            profile_kind="agent",
            profile_name=NAME,
            changes=intent.changes,
            diff=tuple(intent.summary.splitlines()),
        )

    context = ToolContext(agent_registry=AgentRegistry(node), authorize_durable_write=file)
    text = _said(asyncio.run(agent_tool._op_revert(context, "call-r", backup_id)))
    assert "nothing changed yet" in text and "Not restored: provider, temperature" in text
    assert "provider:" not in text and "hosting" not in text.split("\n")[0]
    assert _row(node)["fields"]["hosting"] == "openai"


def test_a_restore_that_fails_half_way_leaves_the_row_as_it_was(
    replaced: tuple[Path, dict[str, Any], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator import profile_actions

    node, _before, backup_id = replaced
    now = _row(node)
    real = profile_actions._write_agent_row_fields
    calls: list[Any] = []

    def once(registry: Any, target_id: str, values: dict[str, Any]) -> None:
        calls.append(values)
        if len(calls) == 1:
            raise OSError("disk went away")
        real(registry, target_id, values)

    monkeypatch.setattr(profile_actions, "_write_agent_row_fields", once)
    with pytest.raises(OSError, match="disk went away"):
        _revert(node, backup_id)
    assert _row(node) == now
