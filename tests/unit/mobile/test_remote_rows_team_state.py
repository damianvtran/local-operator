"""The phone's remote rows carry the owner's team and whether it is attached there.

WHY (operator decision, 2026-12-07): a remote session whose team was dropped on
its owner after the definition was edited on the head must be told apart from
one still running under it, automatically. #5040 gave the desktop's remote rows
``binding.team``/``binding.team_attached``; ``mobile.mesh.remote_session_rows``
published no team at all. These cells pin the phone's FLAT spelling of the same
contract:

* ``team`` is always present on a remote row, ``None`` for no team (this
  route's "always present, null when unknown" rule);
* ``team_attached`` is the owner's bool, OMITTED — never ``None`` — when the
  owner made no claim (an older build, no team, a non-bool), exactly as the
  desktop omits it;
* local phone rows are unchanged (no new keys).

Driven through the real wire parse (``PeerRow.from_json`` →
``peer_session_rows`` → this projection), as the desktop's cell is, so a
regression anywhere on that path shows here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from local_operator.mobile import mesh as mobile_mesh
from local_operator.mobile.daemon import MobileDaemon, SessionEntry, build_app
from local_operator.mobile.types import SessionProjection, SessionRecord
from local_operator.network.projection import PeerFacts, PeerRow
from local_operator.session import peer_rows as peer_rows_mod

PEER = "f" * 32


class _Catalog:
    """The ``catalog`` seam ``peer_session_rows`` takes: one reachable peer."""

    def __init__(self, rows: list[PeerRow]) -> None:
        self._rows = rows
        self._facts = PeerFacts(device_id=PEER, name="build-box", reachable=True)

    def peers(self) -> list[Any]:
        return [self._facts]

    def rows(self) -> list[Any]:
        return list(self._rows)


def _wire(session_id: str, binding: dict[str, Any] | None) -> PeerRow:
    data: dict[str, Any] = {"session_id": session_id, "state": "live"}
    if binding is not None:
        data["binding"] = binding
    return PeerRow.from_json(data, device_id=PEER, device_name="build-box")


@pytest.fixture
def remote_catalogue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "network" / "networks").mkdir(parents=True, exist_ok=True)
    catalogue = _Catalog(
        [
            _wire("a" * 12, {"team": "lopdev", "agent": None, "team_attached": False}),
            _wire("b" * 12, {"team": "lopdev", "agent": None, "team_attached": True}),
            # An older owner: a team, but no ``team_attached`` key at all.
            _wire("c" * 12, {"team": "lopdev", "agent": None}),
            # A malformed claim is no claim (never ``bool("yes")``).
            _wire("e" * 12, {"team": "lopdev", "agent": None, "team_attached": "yes"}),
            # A claim with no team to be about is no claim.
            _wire("f" * 12, {"team": None, "agent": "coder", "team_attached": True}),
            # No binding block at all.
            _wire("1" * 12, None),
        ]
    )
    real = peer_rows_mod.peer_session_rows
    monkeypatch.setattr(
        peer_rows_mod,
        "peer_session_rows",
        lambda root=None, **kwargs: real(None, catalog=catalogue, ttl_s=0),
    )
    return tmp_path


def _by_id(root: Path) -> dict[str, dict[str, Any]]:
    return {row["session_id"]: row for row in mobile_mesh.remote_session_rows(root, pinned=())}


def test_an_owner_s_attached_and_detached_claims_reach_the_phone_row(
    remote_catalogue: Path,
) -> None:
    rows = _by_id(remote_catalogue)

    assert rows["a" * 12]["team"] == "lopdev"
    assert rows["a" * 12]["team_attached"] is False
    assert rows["b" * 12]["team"] == "lopdev"
    assert rows["b" * 12]["team_attached"] is True


def test_an_older_owner_s_row_names_the_team_and_omits_the_claim(
    remote_catalogue: Path,
) -> None:
    row = _by_id(remote_catalogue)["c" * 12]

    assert row["team"] == "lopdev"
    assert "team_attached" not in row, row


def test_a_non_bool_claim_is_omitted_never_coerced(remote_catalogue: Path) -> None:
    row = _by_id(remote_catalogue)["e" * 12]

    assert row["team"] == "lopdev"
    assert "team_attached" not in row, row


@pytest.mark.parametrize("session_id", ["f" * 12, "1" * 12])
def test_no_team_is_null_and_carries_no_claim(remote_catalogue: Path, session_id: str) -> None:
    row = _by_id(remote_catalogue)[session_id]

    # Present-and-null, the route's rule for its other optional fields.
    assert "team" in row and row["team"] is None, row
    assert "team_attached" not in row, row


def test_the_flat_pair_is_the_desktop_s_binding_pair(remote_catalogue: Path) -> None:
    """One helper decides what counts as a claim on both surfaces: for every
    row, the phone's flat pair equals the desktop's ``binding`` minus ``agent``."""
    from local_operator.server.utils.desktop_mesh import remote_session_rows

    desktop = {
        row["id"]: {k: v for k, v in row["binding"].items() if k != "agent"}
        for row in remote_session_rows(remote_catalogue, pins=set())
    }
    phone = {
        session_id: {k: row[k] for k in ("team", "team_attached") if k in row}
        for session_id, row in _by_id(remote_catalogue).items()
    }

    assert phone == desktop
    assert len(phone) == 6


def test_a_local_phone_row_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Remote rows only: the daemon's own rows gain no team keys."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    # A transcript on disk makes the live row user-facing (the listing paints
    # exactly the set the unread aggregate counts).
    session_dir = tmp_path / "config" / "sessions" / "s-local"
    session_dir.mkdir(parents=True)
    (session_dir / "transcript.jsonl").write_text(
        json.dumps(
            {
                "id": "u" * 24,
                "ts": 1_763_000_000.0,
                "type": "message",
                "payload": {"kind": "message", "role": "user", "content": [{"text": "hi"}]},
            }
        )
        + "\n"
    )
    daemon = MobileDaemon(port=0, password="pw123")
    record = SessionRecord(
        pid=101,
        kind="tui",
        session_id="s-local",
        conversation_name="s-local",
        cwd="/tmp",
        model_label="test/model",
        control_port=1,
        control_key="k",
        busy=True,
    )
    entry = SessionEntry(record)
    entry.projection = SessionProjection(
        session_id="s-local", pid=101, kind="tui", conversation_name="s-local"
    )
    daemon.table.entries[record.pid] = entry

    client = TestClient(build_app(daemon), follow_redirects=False)
    assert client.post("/login", data={"password": "pw123"}).status_code in (200, 303)
    rows = {row["session_id"]: row for row in client.get("/api/sessions").json()["sessions"]}

    local = rows["s-local"]
    assert "team" not in local, local
    assert "team_attached" not in local, local
