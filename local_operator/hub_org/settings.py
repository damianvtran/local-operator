"""The ``hub.org.auto_enrol`` setting, read the way the ``/settings`` registry writes it.

WHY THE DEFAULT LIVES HERE. ``settings_io`` keeps the hub stack off its import
path, so the registry carries a literal default and
``tests/unit/test_settings_io.py::_consumer_defaults`` imports THIS constant to
pin that the two cannot drift (AGENTS.md "Adding a configuration key").

New teams, agents and skills download by default. Following later revisions
is a separate opt-in for future automatic downloads only.
Auto-enrol only ever runs for a Radient Team member (:mod:`.eligibility`),
pulls items the machine does not have, links a same-named unlinked local copy
WITHOUT changing its content (``kept-local-linked``: no merge, no model call),
leaves a copy that follows another hub item alone, and never auto-pushes, so
the default costs an ineligible user nothing and an eligible one gets the
catalogue without asking. Turning it off stops new-item pulls only;
already-linked items keep following ``hub.auto_update.*``.

The path is a genuinely NESTED tuple read through ``get_nested_value`` /
``read_config_values`` — never the flat dotted accessor, which would look up a
literal top-level key nothing writes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

DEFAULT_ORG_AUTO_ENROL = True
AUTO_ENROL_PATH = ("hub", "org", "auto_enrol")
AUTO_SYNC_KINDS = ("team", "agent", "skill")
AUTO_SYNC_FIELDS = (*AUTO_SYNC_KINDS, "subscribe")


class SelectionChanged(Exception):
    """The displayed choices are no longer the ones on disk."""


def _from_values(values: Mapping[str, Any] | None) -> bool:
    current: Any = values
    for part in AUTO_ENROL_PATH:
        if not isinstance(current, Mapping) or part not in current:
            return DEFAULT_ORG_AUTO_ENROL
        current = current[part]
    # A hand-edited "false" string is not a bool: it reads as unset rather than
    # as True (``bool("false")``).
    return current if isinstance(current, bool) else DEFAULT_ORG_AUTO_ENROL


def auto_enrol_enabled(config_dir: Path) -> bool:
    """The setting as it is on disk NOW (a LIVE key: no relaunch needed)."""

    try:
        from local_operator.config import read_config_values

        return _from_values(read_config_values(Path(config_dir)))
    except Exception:  # noqa: BLE001 - a torn/unreadable config reads as the default
        return DEFAULT_ORG_AUTO_ENROL


@dataclass(frozen=True)
class TeamSubscription:
    """The verified hub/person/tenant a preference belongs to, never a bearer."""

    base_url: str
    account_id: str
    tenant_id: str

    def binding_key(self) -> str:
        key = json.dumps((self.base_url.rstrip("/"), self.account_id, self.tenant_id))
        return hashlib.sha256(key.encode()).hexdigest()

    def _path(self, config_dir: Path) -> Path:
        # An opt-out must survive sign-out (which clears the gate/cache) but
        # must not carry over to another account, tenant or hub destination.
        return config_dir / "hub" / "team-subscriptions" / f"{self.binding_key()}.json"

    def _read(self, config_dir: Path) -> tuple[dict[str, bool], dict[str, int]]:
        # Keep the original on-disk `enabled` field for older team-only clients.
        # Missing kinds inherit independently; a damaged choice is not permission.
        try:
            value = json.loads(self._path(config_dir).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}, {}
        except (OSError, ValueError, UnicodeError):
            value = None
        if not isinstance(value, dict) or "enabled" not in value:
            return dict.fromkeys(AUTO_SYNC_KINDS, False), {}
        overrides = {"team": value["enabled"] is True}
        overrides.update(
            {key: value[key] is True for key in ("agent", "skill", "subscribe") if key in value}
        )
        epochs = value.get("epochs")
        return overrides, {
            kind: epochs[kind]
            for kind in AUTO_SYNC_KINDS
            if isinstance(epochs, dict) and isinstance(epochs.get(kind), int)
        }

    def activation(self, config_dir: Path, kind: str) -> int:
        """Invalidate only a newly enabled kind's healthy list, not failure backoff."""
        return self._read(config_dir)[1].get(kind, 0)

    @staticmethod
    def _effective(
        config_dir: Path, overrides: dict[str, bool], default: bool | None = None
    ) -> dict[str, bool]:
        # An old enrolment preference never opted in to following revisions.
        if all(k in overrides for k in AUTO_SYNC_KINDS):
            return {"subscribe": False, **overrides}
        if default is None:
            default = auto_enrol_enabled(config_dir)
        return {**dict.fromkeys(AUTO_SYNC_KINDS, default), "subscribe": False, **overrides}

    def selection(self, config_dir: Path, *, default: bool | None = None) -> dict[str, bool]:
        return self._effective(config_dir, self._read(config_dir)[0], default)

    def enabled(self, config_dir: Path) -> bool:
        """Legacy team-only preference, including the agent's subscription ask."""
        return self.selection(config_dir)["team"]

    def set_enabled(
        self, config_dir: Path, enabled: bool, *, admit: Callable[[], bool] | None = None
    ) -> bool:
        return self.set_selection(config_dir, {"team": enabled}, admit=admit)

    def set_selection(
        self,
        config_dir: Path,
        changes: Mapping[str, bool],
        *,
        expected: Mapping[str, bool] | None = None,
        admit: Callable[[], bool] | None = None,
    ) -> bool:
        """Apply one explicit choice atomically. Wake on *any* newly enabled kind."""
        from local_operator.config_writer import config_write_lock
        from local_operator.hub_org.eligibility import _atomic_write

        def check() -> None:
            if admit is not None and not admit():
                raise PermissionError("the signed-in Team account changed")

        with config_write_lock(config_dir):
            overrides, epochs = self._read(config_dir)
            current = self._effective(config_dir, overrides)
            # Legacy writers and global default changes share this lock. Compare
            # the entire displayed snapshot before freezing inherited choices.
            if expected is not None and current != expected:
                raise SelectionChanged
            activated = [k for k in AUTO_SYNC_KINDS if changes.get(k) and not current[k]]
            # The worker may be a different process. Publish the invalidation
            # with the choice, without taking the worker's network lock here.
            for kind in activated:
                epochs[kind] = epochs.get(kind, 0) + 1
            # Do not materialize inherited values on a legacy team-only write.
            overrides.update(changes)
            team = overrides.pop("team")
            _atomic_write(
                self._path(config_dir),
                {"enabled": team, **overrides, "epochs": epochs},
                before_replace=check if admit is not None else None,
            )
        return bool(activated)
