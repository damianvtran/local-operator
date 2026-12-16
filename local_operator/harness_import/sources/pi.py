"""Read Pi v3 from its documented default, not shared Pi/omp env overrides."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from local_operator.harness_import import store
from local_operator.harness_import.sources.omp import (
    PiFamilyAdapter,
    default_pi_agent_dir,
)
from local_operator.harness_import.titles import SOURCE_LABELS
from local_operator.harness_import.types import MemoryRecord, SourceSession


class PiAdapter(PiFamilyAdapter):
    source = "pi"
    label = SOURCE_LABELS["pi"]

    def _agent_dir(self) -> Path | None:
        return default_pi_agent_dir()

    def read_memory(self, sessions: Sequence[SourceSession] = ()) -> list[MemoryRecord]:
        """The documented global AGENTS.md is review material, not durable facts."""
        root = self._agent_dir()
        if root is None:
            return []
        # Pi treats this as instructions across projects. Never follow cwd,
        # project config, alternate instruction paths, credentials or plugins.
        name = "AGENTS.md"
        try:
            raw = store.read_agent_file(root, name, limit=store.MAX_LINE_BYTES)
        except (OSError, store.AgentFileTooLarge):
            return []
        body = raw.decode("utf-8", errors="replace")
        if not body.strip():
            return []
        return [
            MemoryRecord(
                source_id=name,
                title=name,
                body=body,
                uri=str(root / name),
                scope_hint="instruction",
            )
        ]
