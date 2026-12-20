"""A send to an idle peer session past the owner's catalogue cap is delivered.

Real-device report (2026-12-20): node2's hourly ``send(peer="damians-MacBook-Pro",
session="79bddc262663", wake=false)`` was refused ``session_unknown`` three hours
running — "damians-MacBook-Pro does not hold 79bddc262663" — for a real, idle
session on a Mac with 2,070 session directories. The federated catalogue lists
every LIVE session but only the newest ``CATALOG_SCAN_LIMIT`` (200) stored ones:
a cost bound, which the sender's resolver read as an authority.

These cells pin the fix on the real path (two relays on loopback, the CLI's own
``_cmd_pilot``, a real runtime engaged on the owner) and its boundaries:

* RED on the old resolver, GREEN now: an idle session past the cap is resolved by
  asking the named owner about the exact id, and the message lands in that
  session's mailbox with the ordinary ``delivered`` receipt;
* an id the owner does not hold, one held only by another device, a hidden row
  the full listing would hide, and an owner too old to answer an exact-id
  question all keep today's ``session_unknown`` refusal and deliver nothing;
* the owner's exact answer is uncapped yet never wider than its listing, and the
  sender never puts a malformed id on the wire or accepts another device's row.

``CATALOG_SCAN_LIMIT`` is patched small rather than creating 200 directories.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pytest

from local_operator.network import cli as net_cli
from local_operator.network import relay, wire
from local_operator.network.types import MeshRefusal
from local_operator.session import catalog
from local_operator.session import peer_rows as peer_rows_mod
from tests.unit.network import conftest as net_fixtures
from tests.unit.network.test_relay_e2e import (  # noqa: F401 — the two-relay fixture
    _pair,
    devices,
)
from tests.unit.network.test_session_plane import (
    _dial_to,
    _listen,
    _seed_journal,
    _serve_real_sessions,
    _stop_real,
)

Devices = tuple[relay.RelayServer, relay.RelayServer, str, int]

#: The incident's own id: the old idle session the report was addressed to.
TARGET = "79bddc262663"
SENDER = "5e11de75e11d"
NEVER_HELD = "0123456789ab"
CAP = 3
OLD = 1_600_000_000.0


@pytest.fixture()
def peer_pair(request: pytest.FixtureRequest) -> Devices:
    """The shared two-relay fixture under a name these tests can take (F811)."""
    value: Devices = request.getfixturevalue("devices")
    return value


def _age(root: Path, session_id: str, when: float) -> None:
    """Date a seeded session at ``when``, in the field the catalogue RANKS by.

    The rank key is the session's BIRTH (``creation.session_created_at``:
    ``created_at.json``, then ``st_birthtime``), not a file mtime. Linux has no
    ``st_birthtime``, so a fixture that only set mtimes left every row at 0.0
    there, ties broke by id, and the target stayed INSIDE the cap (round 1,
    M-1). Stamping ``created_at.json`` makes the order platform-independent;
    the mtimes still date the activity clock the row's ``started`` reads.
    """
    from local_operator.session import creation

    directory = root / "sessions" / session_id
    creation.ensure_session_created_at(directory, when)
    for path in directory.rglob("*"):
        if path.is_file():
            os.utime(path, (when, when))


def _owner_past_the_cap(root: Path, monkeypatch: pytest.MonkeyPatch, *ids: str) -> None:
    """``ids`` as OLD idle sessions behind ``CAP + 2`` newer ones on the owner."""
    monkeypatch.setattr(catalog, "CATALOG_SCAN_LIMIT", CAP)
    for session_id in ids:
        _seed_journal(root, session_id, ["an old question"])
        _age(root, session_id, OLD)
    for index in range(CAP + 2):
        filler = f"f{index:011x}"
        _seed_journal(root, filler, [f"newer chat {index}"])
        _age(root, filler, OLD + 10_000 + index)


def _listed(server: relay.RelayServer) -> set[str]:
    return {str(row.get("session_id")) for row in server.local_session_rows()}


def _args(**overrides: Any) -> argparse.Namespace:
    base = dict(
        json=True,
        peer="",
        text=["--", "hi"],
        mailbox=True,
        no_wake=True,
        now=False,
        queue=False,
        steps=None,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


class _Rig:
    """Sender A paired (drive) with owner B; B serves real runtimes on engage."""

    def __init__(self, pair: Devices, monkeypatch: pytest.MonkeyPatch) -> None:
        from local_operator.mobile import peer_send
        from tests.unit.network.test_mesh_send_queue import _seed_sender

        self.server_a, self.server_b, _host, _port = pair
        record, _h, _p = _pair(pair, monkeypatch, role="drive")
        host_b, port_b = _listen(self.server_b)
        self.served = _serve_real_sessions(monkeypatch, self.server_b.root)
        self.link = _dial_to(self.server_a, record, host_b, port_b)
        self.monkeypatch = monkeypatch
        monkeypatch.setattr(peer_send, "peer_sender_identity", lambda _pid: {"session_id": SENDER})
        _seed_sender(self.server_a.root)

    def send(self, session_id: str, text: str, capsys: pytest.CaptureFixture[str]) -> Any:
        # The CLI process's ambient root is the SENDER's (the rig's engage hook
        # repoints it at the owner for the owner's own code).
        self.monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(self.server_a.root))
        peer_rows_mod.clear_cache()
        capsys.readouterr()
        rc = net_cli._cmd_pilot(  # noqa: SLF001
            _args(peer=self.server_b.identity.device_id, text=["--", text]),
            verb="send",
            session_id=session_id,
        )
        out = capsys.readouterr().out
        return rc, out

    def landed(self, session_id: str, text: str) -> int:
        served = self.served.get(session_id)
        if served is None:
            return 0
        return sum(1 for row in served.transcript_entries() if text in json.dumps(row))

    def stop(self) -> None:
        try:
            self.link.close("test")
        finally:
            _stop_real(self.served)


# ---------------------------------------------------------------------------
# The real path: two relays on loopback
# ---------------------------------------------------------------------------


def test_a_send_to_an_idle_session_past_the_owners_cap_is_delivered(
    peer_pair: Devices,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server_b = peer_pair[1]
    _owner_past_the_cap(server_b.root, monkeypatch, TARGET)
    # The cell means something only if the owner's LISTING omits the target.
    assert TARGET not in _listed(server_b), "the target is inside the cap; nothing is pinned"
    rig = _Rig(peer_pair, monkeypatch)
    try:
        text = "hourly report 12:55"
        rc, out = rig.send(TARGET, text, capsys)
        payload = json.loads(out)
        assert rc == 0 and payload["ok"] is True, payload
        # The receipt a mailbox send to a stored session gets: delivered on the
        # owner's admission ack, quiet (``--no-wake``), for this exact session.
        assert payload["outcome"] == "delivered", payload
        assert payload["wake"] is False, payload
        assert TARGET in rig.served, "the owner engaged no runtime for the target"
        assert net_fixtures.wait_for(
            lambda: rig.landed(TARGET, text) == 1
        ), "the message never reached the target session on the owner"
    finally:
        rig.stop()


@pytest.mark.parametrize("case", ["never_held", "held_elsewhere", "temporary", "older_owner"])
def test_what_the_owner_does_not_answer_for_keeps_todays_refusal(
    peer_pair: Devices,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    from local_operator.session import temporary

    server_a, server_b = peer_pair[0], peer_pair[1]
    target = TARGET
    if case == "never_held":
        _owner_past_the_cap(server_b.root, monkeypatch)
        target = NEVER_HELD
    elif case == "held_elsewhere":
        # The SENDER holds the id; the named owner does not. Naming B must not
        # route to any other holder.
        _owner_past_the_cap(server_b.root, monkeypatch)
        _seed_journal(server_a.root, TARGET, ["mine, not the owner's"])
    elif case == "temporary":
        # Past the cap AND hidden: a full, uncapped listing would never show it.
        _owner_past_the_cap(server_b.root, monkeypatch, TARGET)
        temporary.write_mark(server_b.root, TARGET, True, by="cli")
        assert temporary.is_marked_path(server_b.root / "sessions" / TARGET)
        assert TARGET not in {
            str(row.get("session_id")) for row in server_b.local_session_rows(uncapped=True)
        }
    else:
        # An owner that predates the exact-id question: today's frame, today's
        # capped answer, today's refusal — never a pass-through.
        _owner_past_the_cap(server_b.root, monkeypatch, TARGET)
    rig = _Rig(peer_pair, monkeypatch)
    asked: list[dict[str, Any]] = []
    if case == "older_owner":
        # The sender's link advertises no exact-id capability, and the owner
        # ignores the field as an older build does (dropped on the wire here, so
        # a fresh link that did advertise it still meets an older owner).
        rig.link.capabilities = rig.link.capabilities - {wire.REMOTE_CATALOG_SESSION_ID_V1}
        real_request = relay.PeerLink.request

        def older_owner(self: relay.PeerLink, frame: dict[str, Any], **kwargs: Any) -> Any:
            if frame.get("op") == "net_catalog":
                asked.append(dict(frame))
                frame = {key: value for key, value in frame.items() if key != "session_id"}
            return real_request(self, frame, **kwargs)

        monkeypatch.setattr(relay.PeerLink, "request", older_owner)
    try:
        text = f"must not arrive ({case})"
        with pytest.raises(MeshRefusal) as refused:
            rig.send(target, text, capsys)
        assert refused.value.code == "session_unknown", refused.value.sentence
        assert f"does not hold {target}" in refused.value.sentence
        if case == "older_owner":
            assert asked and all("session_id" not in frame for frame in asked), asked
        assert rig.served == {}, f"a runtime was engaged on the owner: {list(rig.served)}"
        assert rig.landed(target, text) == 0
    finally:
        rig.stop()


# ---------------------------------------------------------------------------
# The owner's exact answer: uncapped, never wider than its listing
# ---------------------------------------------------------------------------


def _owner(root: Path) -> relay.RelayServer:
    return relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )


class _Link:
    capabilities: frozenset[str] = frozenset()
    device_id = "d_" + "a" * 32


def test_the_owner_answers_an_exact_id_past_its_cap_from_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session import side_conversations
    from local_operator.session.archived import set_archived

    root = tmp_path / "owner"
    archived, side = "a4c41fed0001", "51de0000beef"
    _owner_past_the_cap(root, monkeypatch, TARGET, archived, side)
    assert set_archived(root, archived, True)
    # PRESENCE of the mark is the store's gate (``side_conversations.is_side``).
    (root / "sessions" / side / side_conversations._MARK).write_text(  # noqa: SLF001
        "{}", encoding="utf-8"
    )
    assert side_conversations.is_side(root / "sessions" / side)
    server = _owner(root)
    link: Any = _Link()
    assert TARGET not in _listed(server)
    (row,) = server._one_session_catalog(link, TARGET)["sessions"]  # noqa: SLF001
    assert row["session_id"] == TARGET and row["state"] == "stored"
    # Byte-for-byte the row an uncapped listing carries (the clock aside).
    full = {r["session_id"]: r for r in server.local_session_rows(uncapped=True)}
    assert {k: v for k, v in row.items() if k != "age_s"} == {
        k: v for k, v in full[TARGET].items() if k != "age_s"
    }
    for hidden in (archived, side):
        assert hidden not in full, f"{hidden} is listed; the cell proves nothing"
        assert server._one_session_catalog(link, hidden)["sessions"] == []  # noqa: SLF001
    assert server._one_session_catalog(link, NEVER_HELD)["sessions"] == []  # noqa: SLF001


# ---------------------------------------------------------------------------
# The sender's question: bound to the named owner, validated before the wire
# ---------------------------------------------------------------------------


OWNER = "d_" + "b" * 32
OTHER = "d_" + "c" * 32


def _facts_answer(device_id: str, session_id: str = TARGET) -> dict[str, Any]:
    return {
        "owned": True,
        "published": False,
        "pid": None,
        "record": {
            "session_id": session_id,
            "conversation_name": "hourly",
            "state": "stored",
            "pid": 0,
            "locality": "remote",
            "peer": {
                "device_id": device_id,
                "name": "the-mac",
                "network_id": "n_1",
                "reachable": True,
                "reason": "",
            },
        },
    }


def _stub_relay(
    monkeypatch: pytest.MonkeyPatch, answer: dict[str, Any] | None
) -> list[dict[str, Any]]:
    from local_operator.network import projection, store

    calls: list[dict[str, Any]] = []

    def call(_root: Any, op: str, **fields: Any) -> dict[str, Any] | None:
        calls.append({"op": op, **fields})
        return answer

    monkeypatch.setattr(store, "find_own_relay", lambda _root=None: object())
    monkeypatch.setattr(projection, "_relay_call", call)
    return calls


def test_the_owner_question_returns_only_the_named_owners_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_relay(monkeypatch, _facts_answer(OWNER))
    row = peer_rows_mod.owner_session_row(TARGET, OWNER, tmp_path)
    assert row is not None and row.id == TARGET and row.owner_device == OWNER
    assert row.is_remote and row.reachable and row.name == "hourly"
    assert [(c["op"], c["peer"], c["session_id"]) for c in calls] == [
        ("peer_session_facts", OWNER, TARGET)
    ]
    # Another device's row, or another id, is no answer at all.
    _stub_relay(monkeypatch, _facts_answer(OTHER))
    assert peer_rows_mod.owner_session_row(TARGET, OWNER, tmp_path) is None
    _stub_relay(monkeypatch, _facts_answer(OWNER, session_id=NEVER_HELD))
    assert peer_rows_mod.owner_session_row(TARGET, OWNER, tmp_path) is None
    _stub_relay(monkeypatch, {"owned": False, "published": False, "pid": None, "record": None})
    assert peer_rows_mod.owner_session_row(TARGET, OWNER, tmp_path) is None


@pytest.mark.parametrize("bad", ["", ".", "..", "../outside", "a/b", "a\\b", "x\x00y"])
def test_a_malformed_id_never_reaches_the_wire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    calls = _stub_relay(monkeypatch, _facts_answer(OWNER, session_id=bad))
    assert peer_rows_mod.owner_session_row(bad, OWNER, tmp_path) is None
    assert calls == []


def test_no_relay_means_no_question(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator.network import projection, store

    monkeypatch.setattr(store, "find_own_relay", lambda _root=None: None)
    monkeypatch.setattr(projection, "_relay_call", lambda *_a, **_k: pytest.fail("dialled"))
    assert peer_rows_mod.owner_session_row(TARGET, OWNER, tmp_path) is None


def test_the_resolver_asks_only_an_owner_the_listing_did_not_report_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_resolve_act_target``: a silent owner is not asked again (round 2)."""
    from types import SimpleNamespace

    from local_operator.network import peers
    from local_operator.session import remote_open

    monkeypatch.setattr(
        peers, "resolve_peer", lambda _peer, _root: [SimpleNamespace(device_id=OWNER)]
    )
    monkeypatch.setattr(remote_open, "remote_row_for", lambda _target, _root: None)
    monkeypatch.setattr(peer_rows_mod, "peer_session_holders", lambda *_a, **_k: [])
    monkeypatch.setattr(peer_rows_mod, "peer_session_rows", lambda _root=None: ())
    asked: list[tuple[str, str]] = []
    exact = object()

    def owner_row(session_id: str, owner: str, _root: Any) -> Any:
        asked.append((session_id, owner))
        return exact

    monkeypatch.setattr(peer_rows_mod, "owner_session_row", owner_row)
    silent = peer_rows_mod.UnansweredPeer(OWNER, "the-mac", "no answer")
    snapshot = peer_rows_mod.ListingSnapshot(0.0, (), (silent,), 0, has_catalogue=True)
    monkeypatch.setattr(peer_rows_mod, "cached_listing_snapshot", lambda *_a, **_k: snapshot)
    resolve = net_cli._resolve_act_target  # noqa: SLF001
    assert resolve(TARGET, OWNER, tmp_path) == (None, ())
    assert asked == [], "an owner the same read reported silent was asked again"
    # The owner ANSWERED that read (or there is no read to consult): it is asked.
    answered = peer_rows_mod.ListingSnapshot(0.0, (), (), 0, has_catalogue=True)
    monkeypatch.setattr(peer_rows_mod, "cached_listing_snapshot", lambda *_a, **_k: answered)
    assert resolve(TARGET, OWNER, tmp_path) == (exact, ())
    monkeypatch.setattr(peer_rows_mod, "cached_listing_snapshot", lambda *_a, **_k: None)
    assert resolve(TARGET, OWNER, tmp_path) == (exact, ())
    assert asked == [(TARGET, OWNER), (TARGET, OWNER)]


def test_the_fresh_reread_asks_the_owner_after_a_capped_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_pilot_fresh_row``: the forced listing missed; the owner holds the id."""
    exact = object()
    asked: list[tuple[str, str]] = []

    def owner_row(session_id: str, owner: str, _root: Any) -> Any:
        asked.append((session_id, owner))
        return exact

    monkeypatch.setattr(peer_rows_mod, "read_listing", lambda _root, ttl_s=0: ((), ()))
    monkeypatch.setattr(peer_rows_mod, "owner_session_row", owner_row)
    assert net_cli._pilot_fresh_row(TARGET, OWNER, tmp_path) == (exact, True)  # noqa: SLF001
    assert asked == [(TARGET, OWNER)]
    # A SILENT owner is not asked again: doubt queues, as before.
    silent = peer_rows_mod.UnansweredPeer(OWNER, "the-mac", "no answer")
    monkeypatch.setattr(peer_rows_mod, "read_listing", lambda _root, ttl_s=0: ((), (silent,)))
    assert net_cli._pilot_fresh_row(TARGET, OWNER, tmp_path) == (None, False)  # noqa: SLF001
    assert asked == [(TARGET, OWNER)]
