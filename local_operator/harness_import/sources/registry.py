"""Adapter registry. One place that knows which harnesses exist and how to build them."""

from __future__ import annotations

from pathlib import Path

from local_operator.harness_import.sources.antigravity import AntigravityAdapter
from local_operator.harness_import.sources.base import SourceAdapter
from local_operator.harness_import.sources.chatgpt import ChatGPTAdapter
from local_operator.harness_import.sources.claude import ClaudeAdapter
from local_operator.harness_import.sources.codex import CodexAdapter
from local_operator.harness_import.sources.grokbot import GrokBotAdapter
from local_operator.harness_import.sources.omp import OmpAdapter
from local_operator.harness_import.sources.opencode import OpenCodeAdapter
from local_operator.harness_import.sources.pi import PiAdapter


def build_adapters(config: Path) -> dict[str, SourceAdapter]:
    """The config root anchors Codex's private snapshot and staged imports."""
    adapters: list[SourceAdapter] = [
        ClaudeAdapter(),
        CodexAdapter(config),
        OmpAdapter(),
        OpenCodeAdapter(config),
        PiAdapter(),
        AntigravityAdapter(),
        ChatGPTAdapter(config),
        GrokBotAdapter(config),
    ]
    return {adapter.source: adapter for adapter in adapters}
