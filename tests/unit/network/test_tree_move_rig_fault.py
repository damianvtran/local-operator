"""The two-relay rig's staging fault still bites the real destination code.

WHY A TEST FOR A QA SCRIPT. ``scripts/qa/tree_move_two_relays.py`` breaks the
destination by wrapping ``tree_move.stage_members`` and ``sync.sync_from`` from
outside, because no fault switch may ship in the product. That only works while both
are looked up as module attributes at call time; this runs the rig's own shim text
against the real pull, so a rename shows up here instead of in a two-minute rig run.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from local_operator.network import sync, tree_move
from tests.unit.network.test_mobility import (  # noqa: F401
    Devices,
    pair,
    transfer_only_pair,
)
from tests.unit.network.test_relay_e2e import devices  # noqa: F401
from tests.unit.network.test_tree_move_destination import (
    KIDS,
    PARENT,
    _members,
    _pull,
    _roster,
    _setup,
    _staged_names,
    _TreeSource,
)

RIG = Path(__file__).resolve().parents[3] / "scripts" / "qa" / "tree_move_two_relays.py"


def _rig() -> Any:
    spec = importlib.util.spec_from_file_location("tree_move_two_relays", RIG)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("after", [1, 2])
def test_the_rig_shim_fails_mid_tree_and_nothing_is_left(
    transfer_only_pair: Devices,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    after: int,
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))  # the rig prepends scripts/
    rig = _rig()
    server_a, server_b = _setup(transfer_only_pair, monkeypatch, scratch=1024)
    source = _TreeSource(
        server_b, server_a.identity.device_id, _members(KIDS), _roster(server_a.root, list(KIDS))
    )
    # Registered first so monkeypatch restores the real functions the shim replaces.
    monkeypatch.setattr(tree_move, "stage_members", tree_move.stage_members)
    monkeypatch.setattr(sync, "sync_from", sync.sync_from)
    exec(rig.stage_fault_shim(after=after), {})  # noqa: S102 — the rig's own text

    result, refusal, _ = _pull(server_a, server_b, source)

    fired = [line for line in capfd.readouterr().err.splitlines() if rig.FAULT_FIRED in line]
    assert len(fired) == 1
    # Half-way for real: ``after`` finished children plus the one that then failed.
    assert [kid for kid in KIDS if kid in fired[0]] == list(KIDS[: after + 1])
    assert PARENT in fired[0]
    assert result is None and refusal is not None, (result, refusal)
    assert _staged_names(server_b.root) == []
    for sid in (PARENT, *KIDS):
        assert (server_a.root / "sessions" / sid).is_dir()
        assert not (server_b.root / "sessions" / sid).exists()
