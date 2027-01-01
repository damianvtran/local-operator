"""The desktop's mesh surface: the peer catalogue, the networks tab, the five writes.

WHAT IS PINNED HERE, and each item is a failure the desktop round-1 review
REPRODUCED against a first-cut contract (mesh build plan, Addendum 2):

* **One peer row per DEVICE.** The relay's peer table is one entry per network
  MEMBERSHIP, so a device in two networks arrived twice and the sidebar drew two
  sections holding the same chats.
* **Flat locality fields on a row**, filled on EVERY row including local ones: the
  renderer groups from ``owner_device``/``owner_device_name`` and never from the
  nested transport block, and the merge rule ("an absent key is not a claim") is why
  local rows must be able to UNSET a stale remote mark.
* **The transfer body accepts ``request_id``** — the desktop request models are
  ``extra="forbid"``, so an undeclared key refuses every move — and an unconfirmed
  outcome is never reported as "nothing changed".
* **The token is never in an answer**: the invite route publishes a FILE PATH.
* **The typed confirmation is enforced by the route**, not by the dialog that
  rendered it.
* **A machine in no network costs nothing**: every read answers empty having opened
  no socket and created no directory, and ``include_peers`` absent is byte-identical
  to the pre-mesh answer.

Everything runs against a real store on a real temporary filesystem and through the
real ``errors()`` ladder and response models. The relay is stubbed at
``relay.control_request`` — the ONE seam every mesh read on this plane crosses — so
what is exercised is this backend's own mapping of a relay answer, and a fake that
is asked for an op the route should not have called FAILS rather than returning
nothing.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.network import store as network_store
from local_operator.network import types as network_types
from local_operator.resume import SessionRow
from local_operator.server.routes import capabilities as capabilities_module
from local_operator.server.routes import desktop_mesh, desktop_sessions
from local_operator.server.routes.capabilities import (
    capabilities as capabilities_endpoint,
)
from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.session.attention import AttentionStore
from local_operator.session.cleanup import mark_store

MINE = "a" * 12
OTHER = "b" * 12
PEER = "d_" + "9" * 32
PEER_TWO = "d_" + "8" * 32
NET_ONE = "n_" + "1" * 24
NET_TWO = "n_" + "2" * 24
REQUEST_ID = "6f1c2d3e-4a5b-4c6d-8e7f-0a1b2c3d4e5f"

# THE GATE'S PLACEHOLDER TOKEN. This backend only checks that the bearer matches
# what the env capability names, so the value is arbitrary; it is spelled as a
# WORD, the way the neighbouring desktop suites spell it
# (``test_desktop_attention.py``), so nothing has to guess whether a test fixture
# is a credential — and this suite never reads a real token from the environment
# or from this machine's store.
DESKTOP_TOKEN = "synthetic-desktop-token"

_MISSING = object()


class FakeRelay:
    """``relay.control_request``, recording every op and refusing the unexpected.

    AN OP THE ROUTE SHOULD NOT HAVE CALLED IS A FAILURE rather than a benign empty
    answer: several cells below assert that a refusal happened BEFORE the relay was
    asked (a wrong typed confirmation, an unknown network), and a fake that answered
    everything would let that regress silently.
    """

    def __init__(self, answers: dict[str, Any] | None = None) -> None:
        self.answers = answers or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, record: Any, op: str, *, timeout: float = 5.0, **fields: Any) -> Any:
        self.calls.append((op, fields))
        answer = self.answers.get(op, _MISSING)
        if answer is _MISSING:
            raise AssertionError(
                f"the route asked the relay for {op!r}, which this cell did not stub"
            )
        if isinstance(answer, Exception):
            raise answer
        if callable(answer):
            answer = answer(**fields)
        return {"op": "ack", "req": 1, "detail": answer}

    def ops(self) -> list[str]:
        return [op for op, _fields in self.calls]


@pytest_asyncio.fixture
async def mesh_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The three routers, a real store, and NO network until a test joins one."""
    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", DESKTOP_TOKEN)
    mark_store(tmp_path / "sessions")
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.state.desktop_sessions = DesktopSessions(tmp_path)
    app.include_router(desktop_sessions.router)
    app.include_router(desktop_mesh.router)
    app.include_router(capabilities_module.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {DESKTOP_TOKEN}"},
    ) as client:
        yield client, tmp_path.resolve()


def _join(monkeypatch: pytest.MonkeyPatch, relay: FakeRelay | None = None) -> None:
    """Put a relay record and a network on the machine, so ``has_any_network`` is true."""
    from local_operator.network import relay as relay_mod

    monkeypatch.setattr(relay_mod, "control_request", relay or FakeRelay())
    monkeypatch.setattr(
        network_store,
        "find_own_relay",
        # Advertises the working-set gate like a current relay: a record without
        # it is refused before any control request (review R9, round 2).
        lambda root=None: SimpleNamespace(
            control_port=1, control_key="k", capabilities=list(relay_mod.wire.LINK_CAPABILITIES)
        ),
    )


def _record(root: Path, network_id: str, name: str, *, members: int = 1) -> None:
    """Write a real network record, so the Networks tab has something to read."""
    record = network_types.NetworkRecord(
        network_id=network_id,
        name=name,
        self_device_id=PEER,
        self_role="admin",
    )
    for index in range(members):
        record.members.append(
            network_types.MemberRecord(
                device_id=PEER if index == 0 else PEER_TWO,
                name="mine" if index == 0 else "other",
                role="admin" if index == 0 else "drive",
                capabilities=["list", "drive"] if index else ["admin"],
                endpoints=["10.0.0.1:4200"] if index else ["127.0.0.1:4200"],
                last_seen_at=1789400123.4 if index else None,
            )
        )
    network_store.save(record, root)


def _member(network: dict[str, Any], device_id: str) -> dict[str, Any]:
    for member in network["members"]:
        if member["device_id"] == device_id:
            return member
    raise AssertionError(f"{device_id} is not a member of {network['network_id']}")


def _peer_row(**overrides: Any) -> SessionRow:
    base: dict[str, Any] = {
        "id": OTHER,
        "mtime": 1789400000.0,
        "name": "build box chat",
        "live_state": "idle",
        "locality": "remote",
        "owner_device": PEER,
        "owner_device_name": "build-box",
        "reachable": True,
        "unreachable_reason": "",
    }
    base.update(overrides)
    return SessionRow(**base)


def _seed_session(root: Path, session_id: str, name: str = "local chat") -> None:
    path = root / "sessions" / session_id
    path.mkdir(parents=True, exist_ok=True)
    (path / "created_at.json").write_text("1700000000")
    (path / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(root)}))
    (path / "conversation.json").write_text(json.dumps({"name": name}))


# ---------------------------------------------------------------------------
# The capability keys, and the machine that has no mesh at all
# ---------------------------------------------------------------------------


def test_the_two_mesh_keys_are_advertised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", DESKTOP_TOKEN)
    # ``cast`` rather than a subscript on the union the endpoint returns: the answer's
    # shape is pinned by the response model, and pyright reads ``result`` as optional.
    from starlette.requests import Request

    answer = cast(
        dict[str, Any],
        asyncio.run(capabilities_endpoint(Request({"type": "http", "headers": []}))).result,
    )
    features = cast(dict[str, Any], answer["features"])
    assert features["peers"] == 1
    assert features["session_transfer"] == 1
    # The move's working-set gate (docs/design/move-working-set.md §11.1) is its OWN
    # key: an old dialog keeps working and meets an honest refusal instead.
    assert features["session_transfer_working_set"] == 1


@pytest.mark.asyncio
async def test_no_network_answers_empty_and_creates_nothing(mesh_api) -> None:
    """The zero-peer property, MEASURED: empty answers, and not one file written.

    ``network/networks`` must not exist afterwards — a desktop read that materialised
    a network root on a machine that has never joined one is the regression this
    asserts against, and it is invisible to a suite that only checks the payload.
    """
    client, root = mesh_api
    peers = await client.get("/v1/desktop/peers")
    assert peers.status_code == 200
    assert peers.json()["result"] == {"peers": [], "self_device_id": None, "degraded": []}

    networks = await client.get("/v1/desktop/networks")
    assert networks.status_code == 200
    assert networks.json()["result"] == {"networks": [], "self_device_id": None}

    assert not (root / "network").exists()


@pytest.mark.asyncio
async def test_a_listing_without_include_peers_is_unchanged(mesh_api) -> None:
    """Absent ⇒ today's answer, and the peer projection is never even imported."""
    client, root = mesh_api
    _seed_session(root, MINE)
    default = await client.get("/v1/desktop/sessions")
    assert default.status_code == 200
    body = default.json()["result"]
    assert [row["id"] for row in body["sessions"]] == [MINE]
    assert body["sessions"][0]["locality"] == "local"
    assert not (root / "network").exists()


# ---------------------------------------------------------------------------
# The peer catalogue: one row per device, deduped across networks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_peers_collapse_two_memberships_into_one_row(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A device in two networks is ONE row, and the reason is glossed for a person."""
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    relay = FakeRelay(
        {
            "net_peer_ls": [
                {
                    "device_id": PEER,
                    "name": "build-box",
                    "network_id": NET_ONE,
                    "reachable": False,
                    "reason": "connect_failed:ConnectionRefusedError",
                    "last_seen_at": None,
                },
                {
                    "device_id": PEER,
                    "name": "build-box",
                    "network_id": NET_TWO,
                    "reachable": True,
                    "reason": "",
                    "last_seen_at": 1789400123.4,
                },
            ]
        }
    )
    _join(monkeypatch, relay)
    monkeypatch.setattr(
        "local_operator.session.peer_rows.peer_session_rows",
        lambda root=None, **kwargs: (_peer_row(), _peer_row(id="c" * 12)),
    )
    response = await client.get("/v1/desktop/peers")
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert len(result["peers"]) == 1, result
    row = result["peers"][0]
    assert row["device_id"] == PEER
    assert row["reachable"] is True, "one network reached it, so the device is reachable"
    assert row["unreachable_reason"] == ""
    assert row["last_seen_at"] == 1789400123.4, "the newest stamp any network recorded"
    assert row["session_count"] == 2, "counted from the sidebar's own row set"
    assert row["rtt_ms"] is None, "the transport publishes no latency, so no number is sent"


@pytest.mark.asyncio
async def test_peer_rows_forward_the_version_line_and_never_invent_it(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The relay's ``build``/``capabilities`` keys cross this route VERBATIM.

    Both keys are present with both values on every row (the both-values rule
    ``reachable`` follows, §2.6), and the second half is the half a default
    would break: an OLD relay's entry carries neither key, and the row must
    come out ``{}`` / ``[]`` — "not known" — rather than a filled-in default
    that reads as parity with this build. Where one membership knows and
    another does not, the known value is the one collapsed.
    """
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    relay = FakeRelay(
        {
            "net_peer_ls": [
                {
                    # The same device, listed from its second network with the
                    # version line: a collapse that kept the first row's empty
                    # build would drop the only stamp either row knew.
                    "device_id": PEER,
                    "name": "build-box",
                    "network_id": NET_TWO,
                    "reachable": True,
                    "reason": "",
                    "last_seen_at": None,
                    "build": {"version": "0.64.1", "source_ref": "abc123"},
                    "capabilities": ["mesh-net-v1", "peer-readiness-v1"],
                },
                {
                    "device_id": PEER,
                    "name": "build-box",
                    "network_id": NET_ONE,
                    "reachable": False,
                    "reason": "connect_failed:ConnectionRefusedError",
                    "last_seen_at": None,
                },
                {
                    # An OLD RELAY: no build/capabilities keys at all.
                    "device_id": PEER_TWO,
                    "name": "old-box",
                    "network_id": NET_ONE,
                    "reachable": True,
                    "reason": "",
                    "last_seen_at": None,
                },
            ]
        }
    )
    _join(monkeypatch, relay)
    response = await client.get("/v1/desktop/peers")
    assert response.status_code == 200, response.text
    by_id = {row["device_id"]: row for row in response.json()["result"]["peers"]}
    known = by_id[PEER]
    assert known["build"] == {"version": "0.64.1", "source_ref": "abc123"}
    assert known["capabilities"] == ["mesh-net-v1", "peer-readiness-v1"]
    old = by_id[PEER_TWO]
    assert old["build"] == {}, "an absent stamp must survive as 'not known'"
    assert old["capabilities"] == [], "an absent list must survive as 'not known'"
    assert "build" in old and "capabilities" in old


@pytest.mark.asyncio
async def test_a_peer_in_two_networks_counts_its_sessions_once(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA round 1, Q1: ``session_count`` counts SESSIONS, not memberships.

    Measured on three real paired devices: the peer that shares two networks with this
    machine holds two conversations and reported ``session_count: 4`` — every reader of
    this field was told twice what the sidebar (which counts its own grouped rows) drew,
    and the field is the only count any surface that does not group rows can use. The
    producer now de-duplicates by id, and this counts a SET of ids as well, so the
    number means what it says whichever half hands the rows over.
    """
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _join(
        monkeypatch,
        FakeRelay(
            {
                "net_peer_ls": [
                    {
                        "device_id": PEER,
                        "name": "build-box",
                        "network_id": NET_ONE,
                        "reachable": True,
                        "reason": "",
                        "last_seen_at": None,
                    }
                ]
            }
        ),
    )
    monkeypatch.setattr(
        "local_operator.session.peer_rows.peer_session_rows",
        # The shape the relay's fan-out produced for a device in two networks: one row
        # per shared network, so two conversations arrive as four rows.
        lambda root=None, **kwargs: (
            _peer_row(id="c" * 12),
            _peer_row(id="d" * 12),
            _peer_row(id="c" * 12),
            _peer_row(id="d" * 12),
        ),
    )
    row = (await client.get("/v1/desktop/peers")).json()["result"]["peers"][0]
    assert row["session_count"] == 2, row


@pytest.mark.asyncio
async def test_an_unreachable_peer_carries_glossed_words(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The raw token never reaches a renderer; the sentence a person reads does."""
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _join(
        monkeypatch,
        FakeRelay(
            {
                "net_peer_ls": [
                    {
                        "device_id": PEER,
                        "name": "build-box",
                        "network_id": NET_ONE,
                        "reachable": False,
                        "reason": "connect_failed:ConnectionRefusedError",
                        "last_seen_at": None,
                    }
                ]
            }
        ),
    )
    monkeypatch.setattr(
        "local_operator.session.peer_rows.peer_session_rows", lambda root=None, **kwargs: ()
    )
    row = (await client.get("/v1/desktop/peers")).json()["result"]["peers"][0]
    assert row["reachable"] is False
    assert row["unreachable_reason"], "an unreachable peer must say why"
    assert "ConnectionRefusedError" not in row["unreachable_reason"]
    assert row["session_count"] is None, "an unreachable device cannot claim an empty catalogue"


@pytest.mark.asyncio
async def test_peers_refuses_when_a_network_exists_and_no_relay_answers(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A configured machine with no relay gets a NAMED remedy, not an empty list.

    Reporting ``peers: []`` there would say "you have no peers" about a device the
    user paired yesterday, which is the silent-empty answer every mesh surface here
    refuses by name.
    """
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(network_store, "find_own_relay", lambda root=None: None)
    response = await client.get("/v1/desktop/peers")
    assert response.status_code == 503, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "relay_unavailable"
    # E2a note: this refusal is a `MeshRefusal` (network/types), not the
    # message-envelope family — it keeps `{code, message}` for now.
    assert "lop network start" in detail["message"]


# ---------------------------------------------------------------------------
# The networks tab: per network, and never collapsed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_networks_keep_a_device_in_two_networks_as_two_memberships(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The graph draws one node with two edges, so the route must not collapse."""
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _record(root, NET_ONE, "home", members=2)
    _record(root, NET_TWO, "lab", members=2)
    relay = FakeRelay(
        {
            # ONE ENTRY PER NETWORK MEMBERSHIP, which is what the relay answers and
            # why the peer CATALOGUE has to collapse them. Here they must NOT be
            # collapsed: each network's own edge is the tab's subject.
            "net_peer_ls": [
                {
                    "device_id": PEER_TWO,
                    "name": "other",
                    "network_id": NET_ONE,
                    "reachable": True,
                    "reason": "",
                },
                {
                    "device_id": PEER_TWO,
                    "name": "other",
                    "network_id": NET_TWO,
                    "reachable": False,
                    "reason": "asked, and it did not answer",
                },
            ],
            # Answered per network, so the two rows cannot come back wearing one
            # network's id (the relay's own answer always describes the network it
            # was asked about).
            "net_show": lambda network="", **kwargs: {
                "network_id": network,
                "name": "home" if network == NET_ONE else "lab",
                "epoch": 3,
                "trust": "active",
                "members_detail": [
                    {
                        "device_id": PEER,
                        "name": "mine",
                        "role": "admin",
                        "capabilities": ["admin"],
                        "active": True,
                        "suspect": False,
                        "endpoints": ["127.0.0.1:4200"],
                    },
                    {
                        "device_id": PEER_TWO,
                        "name": "other",
                        "role": "drive",
                        "capabilities": ["list", "drive"],
                        "active": True,
                        "suspect": False,
                        "endpoints": ["10.0.0.1:4200"],
                    },
                ],
            },
        }
    )
    _join(monkeypatch, relay)
    response = await client.get("/v1/desktop/networks")
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["self_device_id"] == PEER
    assert len(result["networks"]) == 2, "two networks are two rows"
    by_id = {net["network_id"]: net for net in result["networks"]}
    assert set(by_id) == {NET_ONE, NET_TWO}
    # The device in BOTH networks is a member of both, with its own reachability per
    # network rather than one collapsed verdict — the edge the flat catalogue cannot
    # express and the reason this route exists.
    for net in result["networks"]:
        assert any(member["device_id"] == PEER_TWO for member in net["members"]), net
    one = _member(by_id[NET_ONE], PEER_TWO)
    two = _member(by_id[NET_TWO], PEER_TWO)
    assert one["reachable"] is True
    assert one["reason"] == ""
    assert two["reachable"] is False
    assert two["reason"] == "asked, and it did not answer"
    # THIS DEVICE IS NEVER "unreachable": the relay's peer table skips the device that
    # owns it, so a join that read absence as a verdict drew this machine as dead with
    # "it did not answer" beside it (measured on a live single-device network).
    self_member = _member(by_id[NET_ONE], PEER)
    assert self_member["reachable"] is True
    assert self_member["reason"] == ""
    # The one field ``network_detail`` does not publish, read from the record the
    # relay just refreshed — and read PER MEMBER, not per network.
    assert _member(by_id[NET_ONE], PEER)["last_seen_at"] is None
    assert two["last_seen_at"] == 1789400123.4


@pytest.mark.asyncio
async def test_networks_still_answer_with_no_relay(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tab lists what the device knows and says nobody was reachable."""
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _record(root, NET_ONE, "home", members=2)
    monkeypatch.setattr(network_store, "find_own_relay", lambda root=None: None)
    result = (await client.get("/v1/desktop/networks")).json()["result"]
    assert len(result["networks"]) == 1
    members = result["networks"][0]["members"]
    assert len(members) == 2, "the members come from this device's own record"
    # THE OTHER DEVICE is unreachable, and the tab says why in this file's own words: a
    # stopped relay is not a peer that stayed silent, and the remedy differs.
    other = _member(result["networks"][0], PEER_TWO)
    assert other["reachable"] is False
    assert "relay" in other["reason"], other
    # THIS DEVICE is not a probe result at all — the answer carries its own id.
    self_member = _member(result["networks"][0], PEER)
    assert self_member["reachable"] is True
    assert result["self_device_id"] == PEER


# ---------------------------------------------------------------------------
# include_peers on the list and the search
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_include_peers_adds_remote_rows_with_flat_fields(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _seed_session(root, MINE)
    _join(monkeypatch)
    monkeypatch.setattr(
        "local_operator.session.peer_rows.peer_session_rows",
        lambda root=None, **kwargs: (
            _peer_row(),
            _peer_row(
                id="c" * 12, reachable=False, unreachable_reason="asked, and it did not answer"
            ),
        ),
    )
    body = await client.get("/v1/desktop/sessions?include_peers=true")
    assert body.status_code == 200, body.text
    rows = body.json()["result"]["sessions"]
    assert [row["id"] for row in rows] == [MINE, OTHER, "c" * 12]
    remote = rows[1]
    assert remote["locality"] == "remote"
    assert remote["owner_device"] == PEER
    assert remote["owner_device_name"] == "build-box"
    assert remote["reachable"] is True
    assert remote["unreachable_reason"] == ""
    unreachable = rows[2]
    assert unreachable["reachable"] is False
    assert unreachable["unreachable_reason"] == "asked, and it did not answer"
    local = rows[0]
    # THE LOCAL ROW CARRIES THE SAME KEYS with the local answer: a client's merge is
    # "an absent key is not a claim", so the row a session moved away from must be
    # able to unset the mark rather than keep a stale one.
    for key, value in (
        ("owner_device", ""),
        ("owner_device_name", ""),
        ("unreachable_reason", ""),
        ("reachable", True),
    ):
        assert local[key] == value, key


@pytest.mark.asyncio
async def test_search_include_peers_matches_by_name_and_never_by_body(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _join(monkeypatch)
    monkeypatch.setattr(
        "local_operator.session.peer_rows.peer_session_rows",
        lambda root=None, **kwargs: (
            _peer_row(),
            _peer_row(id="c" * 12, name="something else"),
        ),
    )
    body = await client.get("/v1/desktop/sessions/search?q=build&include_peers=true")
    assert body.status_code == 200, body.text
    hits = body.json()["result"]["sessions"]
    assert [hit["id"] for hit in hits] == [OTHER]
    hit = hits[0]
    assert hit["rank"] == 0, "a name match is the catalogue's own name tier"
    assert hit["body_match"] is False, "a peer's transcript is not on this disk"
    assert hit["locality"] == "remote"
    assert hit["owner_device"] == PEER


@pytest.mark.asyncio
async def test_a_remote_row_carries_the_started_claim_as_its_creation_time(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``created_at`` rides the remote row, from the SAME resolved value as ``mtime``.

    The producer (``session/peer_rows._started_epoch``) resolves the peer's
    ``started`` claim into both keys — the local half's rows already carry
    ``created_at`` (the catalogue's own row shape), so a remote row that
    omitted it was the one row a client's merge could never settle. The claim
    is the claim; the no-claim stays the no-claim ``0.0``, the same direction
    ``mtime`` lands it.
    """
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _join(monkeypatch)
    monkeypatch.setattr(
        "local_operator.session.peer_rows.peer_session_rows",
        lambda root=None, **kwargs: (
            _peer_row(mtime=1789400999.0, created_at=1789400999.0),
            _peer_row(id="c" * 12, mtime=0.0, created_at=0.0),
        ),
    )
    body = await client.get("/v1/desktop/sessions?include_peers=true")
    assert body.status_code == 200, body.text
    remote = [row for row in body.json()["result"]["sessions"] if row["locality"] == "remote"]
    claimed, bare = remote
    assert claimed["created_at"] == claimed["mtime"] == 1789400999.0
    assert bare["created_at"] == bare["mtime"] == 0.0


def test_a_peers_last_user_claim_is_forwarded_and_absence_is_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """number-or-absent, the sidebar lane's contract: a claim rides, else the key's gone.

    A numeric claim — a number, or the numeric-string spelling the peer
    boundary documents — is forwarded under the same key; anything
    ``peer_number`` refuses (absent, a bool, garbage) is OMITTED, never minted
    and never a null, so the old ``float(True)``-becomes-``1.0`` hazard cannot
    come back through here and the UI's merge reads absence as no claim,
    falling back to ``created_at``, then catalogue order.

    The rows are plain ``SessionRow`` rows carrying the field the producer
    slice landed (``last_user_at``, defaulted ``None``). This cell's earlier
    carrier — a ``SessionRow`` subclass holding the attribute — became the
    pyright error "cannot override ... because parent class ... is a named
    tuple" the moment the field itself arrived, which is the
    field-is-the-carrier shape the subclass comment predicted; the claim is
    now a constructor keyword.
    """
    from local_operator.server.utils.desktop_mesh import remote_session_rows
    from local_operator.session import peer_rows as peer_rows_mod

    # The one read that does not come from the stubbed producer: this device
    # must LOOK like it is in a network, or ``remote_session_rows`` answers []
    # before it ever asks for rows (the zero-network guard).
    (tmp_path / "network" / "networks").mkdir(parents=True, exist_ok=True)
    claimed = SessionRow(OTHER, 1789400000.0, "build box chat", last_user_at=1789400111.5)
    bare = SessionRow("c" * 12, 1789400000.0, "no claim")
    bool_claim = SessionRow("d" * 12, 1789400000.0, "old peer", last_user_at=cast(Any, True))
    monkeypatch.setattr(
        peer_rows_mod, "peer_session_rows", lambda root=None, **kwargs: (claimed, bare, bool_claim)
    )

    rows = remote_session_rows(tmp_path, pins=set())

    assert rows[0]["last_user_at"] == 1789400111.5
    assert "last_user_at" not in rows[1], "absent is the spelling, never a minted null"
    assert "last_user_at" not in rows[2], "a bool is a claim that is not a number — refused"


# ---------------------------------------------------------------------------
# Invite and remove: the token is written, the name is typed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invite_answers_a_path_and_never_a_token(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _record(root, NET_ONE, "home")
    relay = FakeRelay(
        {
            "net_invite": {
                "invite_id": "inv_1",
                "path": str(root / "network" / "outbox" / "inv_1.invite"),
                "expires_at": 1789412400.0,
                "token": "SUPER-SECRET-TOKEN",
            }
        }
    )
    _join(monkeypatch, relay)
    response = await client.post(f"/v1/desktop/networks/{NET_ONE}/invite", json={"role": "drive"})
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result == {
        "token_path": str(root / "network" / "outbox" / "inv_1.invite"),
        "expires_at": 1789412400.0,
    }
    assert "SUPER-SECRET-TOKEN" not in response.text, "the token must not cross this API"


@pytest.mark.asyncio
async def test_invite_refuses_an_unknown_network_and_an_unknown_role(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _record(root, NET_ONE, "home")
    _join(monkeypatch)
    unknown = await client.post("/v1/desktop/networks/nowhere/invite", json={"role": "drive"})
    assert unknown.status_code == 404, unknown.text
    assert unknown.json()["detail"]["code"] == "unknown_network"
    bad_role = await client.post(f"/v1/desktop/networks/{NET_ONE}/invite", json={"role": "root"})
    assert bad_role.status_code == 422, bad_role.text


@pytest.mark.asyncio
async def test_remove_member_requires_the_network_name_typed_exactly(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _record(root, NET_ONE, "home")
    relay = FakeRelay({"net_member_rm": {"network_id": NET_ONE, "removed": PEER_TWO, "epoch": 4}})
    _join(monkeypatch, relay)

    wrong = await client.request(
        "DELETE",
        f"/v1/desktop/networks/{NET_ONE}/members/{PEER_TWO}",
        json={"confirm": "home-lab"},
    )
    assert wrong.status_code == 409, wrong.text
    assert wrong.json()["detail"]["code"] == "confirmation_mismatch"
    assert relay.ops() == [], "a wrong confirmation must not reach the relay at all"

    # A PADDED NAME IS NOT THE NAME (QA round 1, Q7). This route used to strip before
    # comparing, which made the backend the LOOSER of the two gates: the tab keeps
    # Remove disabled for ``" home "`` while a request carrying it removed the device,
    # so one act answered two ways depending on the door it came through.
    padded = await client.request(
        "DELETE",
        f"/v1/desktop/networks/{NET_ONE}/members/{PEER_TWO}",
        json={"confirm": " home "},
    )
    assert padded.status_code == 409, padded.text
    assert padded.json()["detail"]["code"] == "confirmation_mismatch"
    assert relay.ops() == [], "a padded name is a wrong name, not a trimmed one"

    right = await client.request(
        "DELETE",
        f"/v1/desktop/networks/{NET_ONE}/members/{PEER_TWO}",
        json={"confirm": "home"},
    )
    assert right.status_code == 200, right.text
    assert right.json()["result"] == {"network_id": NET_ONE, "removed": PEER_TWO, "epoch": 4}
    assert relay.ops() == ["net_member_rm"]


@pytest.mark.asyncio
async def test_remove_member_refusal_keeps_the_relays_sentence(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _record(root, NET_ONE, "home")
    from local_operator.network.types import MeshRefusal

    _join(
        monkeypatch,
        FakeRelay({"net_member_rm": MeshRefusal("unknown_member", "d_x is not a member of home")}),
    )
    response = await client.request(
        "DELETE",
        f"/v1/desktop/networks/{NET_ONE}/members/d_x",
        json={"confirm": "home"},
    )
    assert response.status_code == 409, response.text
    assert response.json()["detail"] == {
        "code": "unknown_member",
        "message": "d_x is not a member of home",
    }


# ---------------------------------------------------------------------------
# Create on a peer
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_on_a_peer_mints_there_and_keeps_the_id(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    relay = FakeRelay({"peer_session_create": {"session_id": OTHER, "admitted": False}})
    _join(monkeypatch, relay)
    response = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": REQUEST_ID, "cwd": str(root), "peer": PEER},
    )
    assert response.status_code == 200, response.text
    created = response.json()["result"]
    assert created["session_id"] == OTHER
    assert created["binding"] == {"agent": None, "team": None}
    assert created["replayed"] is False
    op, fields = relay.calls[0]
    assert op == "peer_session_create"
    assert fields["peer"] == PEER
    # THE WORKING DIRECTORY TRAVELS, AND THE PEER IS WHAT CHECKS IT (QA round 1, Q9).
    # This asserted the opposite ("a path on THIS machine means nothing on the peer")
    # and that was the bug: the field is what the pane's own hint promises to check
    # ("Must exist on <peer>"), dropping it made the promise unkeepable, and a
    # non-existent directory created a conversation in the peer's home folder with a
    # 200. The path is meaningless HERE — the peer refuses it if it does not exist
    # there — which is why the route forwards it rather than resolving it locally.
    assert fields["cwd"] == str(root)


@pytest.mark.asyncio
async def test_a_promptless_create_on_a_peer_reports_the_warm_state_it_is_given(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 1, MAJOR 2: the peer's warm state has to SURVIVE the boundary.

    The peer's own reply for a promptless create is measured, not imagined: the session
    directory exists, its row reads ``state=stored, pid=0``, and the runtime is still
    joining, so the reply carries ``warming: true``, ``admitted: false`` and
    ``model: {"applied": false, "detail": …}``. This route declares
    ``response_model=CRUDResponse[CreatedSession]`` and ``CreatedSession`` was
    ``binding``/``session_id``/``replayed``, so response validation DROPPED every one
    of those fields — the desktop could not tell "joining" from "ready" and had no
    field in which to tell the truth. The assertion therefore runs through the ROUTE,
    which is the thing that drops fields; reading the model would have proved nothing.
    """
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    relay = FakeRelay(
        {
            "peer_session_create": {
                "session_id": OTHER,
                "admitted": False,
                "duplicate": False,
                "warming": True,
                "detail": "",
                "model": {
                    "applied": False,
                    "detail": "the runtime is joining; the model is applied when it arrives",
                },
                "record": {"state": "stored", "pid": 0},
            }
        }
    )
    _join(monkeypatch, relay)
    response = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": REQUEST_ID, "cwd": str(root), "peer": PEER},
    )
    assert response.status_code == 200, response.text
    created = response.json()["result"]
    assert created["session_id"] == OTHER
    # THE ONE FACT THE CALLER NEEDS is that the conversation is NOT ready yet, and the
    # pair is what says which kind of not-ready: still joining, or never came up.
    assert created["warming"] is True, created
    assert created["admitted"] is False, created
    assert created["model"]["applied"] is False, created
    assert "joining" in created["model"]["detail"], created
    assert created["detail"] == "", created


@pytest.mark.asyncio
async def test_an_absent_cwd_on_a_peer_create_means_the_peer_decides(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 1, MINOR 3: "the peer decides" has to be EXPRESSIBLE.

    ``relay._resolve_peer_cwd`` documents an empty ``cwd`` as the peer-decides case (the
    peer's own home), but ``CreateSession.cwd`` was ``min_length=1``, so the documented
    shape was unreachable through this route — and the renderer's untouched-field path
    sends THIS machine's absolute path instead, which the peer now refuses with a 409
    where it used to "succeed" quietly in the peer's home folder. Absence is now the
    peer-decides case, forwarded empty because only the peer can resolve it.
    """
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    relay = FakeRelay({"peer_session_create": {"session_id": OTHER, "admitted": True}})
    _join(monkeypatch, relay)
    response = await client.post(
        "/v1/desktop/sessions", json={"request_id": REQUEST_ID, "peer": PEER}
    )
    assert response.status_code == 200, response.text
    assert response.json()["result"]["session_id"] == OTHER
    _op, fields = relay.calls[0]
    assert fields["cwd"] == "", "an absent cwd must reach the peer as the empty value"


@pytest.mark.asyncio
async def test_a_local_create_still_has_to_name_a_folder(mesh_api) -> None:
    """The other half of MINOR 3, on the path where empty is NOT the peer's decision.

    Without a peer there is nobody to decide, and ``Path("")`` resolves to the SERVER's
    working directory — so accepting an empty value here would start a conversation in a
    directory the user never named, one field away from the shape that legitimately
    means "somebody else decides". It stays a 422, exactly as ``min_length=1`` gave.
    """
    client, _root = mesh_api
    for body in ({"request_id": REQUEST_ID}, {"request_id": REQUEST_ID, "cwd": ""}):
        response = await client.post("/v1/desktop/sessions", json=body)
        assert response.status_code == 422, (body, response.text)


@pytest.mark.asyncio
async def test_create_on_a_peer_with_no_relay_is_unconfirmed_and_replayable(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A create nobody could answer is 503 (unconfirmed), never 409 (nothing changed).

    Both directions matter: the renderer must not tell the user nothing was created
    when the frame may have landed, and a retry must replay this answer rather than
    mint a second conversation on the peer.
    """
    client, root = mesh_api
    (root / "network").mkdir(exist_ok=True)
    monkeypatch.setattr(network_store, "find_own_relay", lambda root=None: None)
    body = {"request_id": REQUEST_ID, "cwd": str(root), "peer": PEER}
    first = await client.post("/v1/desktop/sessions", json=body)
    assert first.status_code == 503, first.text
    assert first.json()["detail"]["code"] == "relay_unavailable"
    second = await client.post("/v1/desktop/sessions", json=body)
    assert second.status_code == 503, second.text
    assert second.json()["detail"] == first.json()["detail"], "the answer is replayed"


@pytest.mark.asyncio
async def test_create_on_a_peer_forwards_the_target_and_answers_the_peers_binding(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The picked agent TRAVELS, and the answer names what the peer recorded.

    This cell used to assert a 422 with "pick the target after moving it home" —
    the honest refusal for a build in which a definition could not cross the mesh.
    It now has to assert the opposite, and the two things that make the opposite
    safe: the frame carries the pick as a PROFILE (the picker's own vocabulary —
    a role/specialist/seed; the legacy ``agent_name`` slot is a different thing),
    and the binding that comes back is the PEER's answer rather than a local
    resolution against a registry that does not hold the session.
    """
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    relay = FakeRelay(
        {
            "peer_session_create": {
                "session_id": "9f3ac1e0b7d2",
                "agent": {
                    "name": "reviewer",
                    "id": "a_1",
                    "kind": "role",
                    "instructions_applied": True,
                    "detail": "",
                },
                "team": None,
                "model": {"applied": True, "detail": ""},
            }
        }
    )
    _join(monkeypatch, relay)
    response = await client.post(
        "/v1/desktop/sessions",
        json={
            "request_id": REQUEST_ID,
            "cwd": str(root),
            "peer": PEER,
            "target": {"kind": "agent", "name": "reviewer"},
        },
    )
    assert response.status_code == 200, response.text
    # The create route answers through ``CRUDResponse``, so the payload is under
    # ``result`` (the sibling cells read refusals off ``detail`` instead).
    body = response.json()["result"]
    assert body["session_id"] == "9f3ac1e0b7d2"
    assert body["binding"] == {"agent": "reviewer", "team": None}
    assert body["identity"]["agent"]["instructions_applied"] is True
    op, fields = relay.calls[0]
    assert op == "peer_session_create"
    assert fields["profile"] == "reviewer", "the pick travels in the profile slot"
    assert "agent_name" not in fields, "the legacy slot is a different identity"
    assert fields["peer"] == PEER
    # The peer is asked, and this device does NOT validate the name against its own
    # registry first: the store the session will live in is the only authority for
    # whether the name resolves there.
    assert relay.ops() == ["peer_session_create"]


@pytest.mark.asyncio
async def test_a_peer_agent_whose_instructions_were_not_applied_is_not_bound(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The create's binding agrees with the listing the sidebar polls next.

    Review round 1, R2 on #2754: the peer names a legacy (non-attachable) agent
    in its reply with ``instructions_applied: false`` but records no agent on the
    session's attachment, so its listing reads ``agent: null``. Binding the name
    here drew a badge that the next poll took away.
    """
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    relay = FakeRelay(
        {
            "peer_session_create": {
                "session_id": "9f3ac1e0b7d2",
                "agent": {
                    "name": "legacy-helper",
                    "id": "",
                    "kind": "agent",
                    "instructions_applied": False,
                    "detail": "",
                },
                "team": None,
            }
        }
    )
    _join(monkeypatch, relay)
    response = await client.post(
        "/v1/desktop/sessions",
        json={
            "request_id": REQUEST_ID,
            "cwd": str(root),
            "peer": PEER,
            "target": {"kind": "agent", "name": "legacy-helper"},
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()["result"]
    assert body["binding"] == {"agent": None, "team": None}
    assert body["identity"]["agent"]["instructions_applied"] is False


@pytest.mark.asyncio
async def test_a_config_auto_create_on_a_peer_requests_unattended(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(a, desktop) The saved ``auto`` mode implies ``yolo`` on the wire.

    The desktop builder used to send no ``yolo`` at all — the operator's
    full-auto never followed a create to the peer. The bit comes from
    ``session_factory.saved_tool_approval_is_auto(root)`` — the ONE derivation —
    and travels as a REAL boolean (``wire.yolo_requested`` accepts only exact
    spellings; a string would be a request that cannot arrive).
    """
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    ConfigManager(root).set_config_value("tool_approval_mode", "auto")
    relay = FakeRelay({"peer_session_create": {"session_id": OTHER, "admitted": True}})
    _join(monkeypatch, relay)

    response = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": REQUEST_ID, "cwd": str(root), "peer": PEER},
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["unattended_notice"] == "", "a granted request has nothing to notice"
    _op, fields = relay.calls[0]
    assert fields["yolo"] is True, fields


@pytest.mark.asyncio
async def test_a_refused_unattended_request_falls_back_attended_with_the_notice(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(b, desktop) ``not_permitted`` => attended retry + the notice ON THE REPLY.

    Three things in one cell, because they are one behaviour: the first attempt
    carries ``yolo``; the retry drops ONLY ``yolo`` (its body is otherwise
    byte-identical — a changed body is a changed intent, so it is a fresh call,
    never a replay); and the notice crosses the route INTO the response model —
    the boundary where this plane keeps losing undeclared fields, so ``""``
    would be indistinguishable from "declared but dropped" without asserting a
    real sentence here.
    """
    from local_operator.network.types import MeshRefusal

    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    ConfigManager(root).set_config_value("tool_approval_mode", "auto")
    attempts: list[dict[str, Any]] = []

    def answer(**fields: Any) -> dict[str, Any]:
        attempts.append(dict(fields))
        if len(attempts) == 1:
            raise MeshRefusal(
                "not_permitted",
                "a session created on another device can start unattended (yolo) only "
                f"when {PEER} grants the requesting member 'unattended'.",
            )
        return {"session_id": OTHER, "admitted": True}

    relay = FakeRelay({"peer_session_create": answer})
    _join(monkeypatch, relay)

    response = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": REQUEST_ID, "cwd": str(root), "peer": PEER},
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["session_id"] == OTHER
    notice = result["unattended_notice"]
    assert "created attended" in notice, notice
    assert f"approve setup for {PEER} in the Mesh tab on {PEER}" in notice, notice
    assert "ask for approvals" in notice, notice
    assert "covers future sends from this device, not this conversation" in notice, notice
    # The wire shape: one refusal, one retry, ``yolo`` the only difference.
    first, second = attempts
    assert first.pop("yolo") is True
    assert second == first, (first, second)


@pytest.mark.asyncio
async def test_a_config_ask_create_on_a_peer_sends_no_yolo_and_no_notice(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(d, desktop) No saved ``auto`` => today's exact body, byte for byte.

    The desktop's attended create has NEVER carried a ``yolo`` key; this pins
    that the new read cannot start sending one (a ``false`` would also be a wire
    change), and that no notice rides a create that asked for nothing.
    """
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    relay = FakeRelay({"peer_session_create": {"session_id": OTHER, "admitted": True}})
    _join(monkeypatch, relay)

    response = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": REQUEST_ID, "cwd": str(root), "peer": PEER},
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["unattended_notice"] == ""
    _op, fields = relay.calls[0]
    assert fields == {"peer": PEER, "cwd": str(root)}, fields


@pytest.mark.asyncio
async def test_create_on_a_peer_that_stopped_answering_is_unconfirmed_not_retried(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one refusal that must NOT release its request id: the session may exist."""
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    from local_operator.network.types import MeshRefusal

    _join(
        monkeypatch,
        FakeRelay(
            {"peer_session_create": MeshRefusal("peer_unreachable", "d_x stopped answering")}
        ),
    )
    body = {"request_id": REQUEST_ID, "cwd": str(root), "peer": PEER}
    first = await client.post("/v1/desktop/sessions", json=body)
    assert first.status_code == 503, first.text
    assert first.json()["detail"]["code"] == "peer_unreachable"
    second = await client.post("/v1/desktop/sessions", json=body)
    assert second.status_code == 503, second.text


@pytest.mark.asyncio
async def test_a_create_on_a_peer_seeds_the_id_every_route_resolves(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE OPERATOR'S DEFECT, at the route: the id resolves the moment it answers.

    The create mints the conversation ON the peer and answers with the id; every
    other route (events, command entities, send) resolves a peer id through
    ``session/peer_rows``' cached listing, refreshed on the sidebar's cadence.
    Unseeded, the id resolved nowhere until the next federated read — the live
    trace: create 02:25:52, every resolution 404ing at .631-.640, resolved only
    by the 02:26:39 federated read, with the send refused "This conversation no
    longer exists, so your message wasn't sent". This cell drives the REAL route
    and then the CACHE-ONLY lookup every resolver pays: the row must be there,
    must carry the destination and the name this device's own records know, and
    must cost no wire op beyond the create itself.
    """
    client, root = mesh_api
    record = network_types.NetworkRecord(
        network_id=NET_ONE, name="home", self_device_id=MINE, self_role="admin"
    )
    record.members.append(
        network_types.MemberRecord(device_id=PEER, name="build-box", role="drive")
    )
    network_store.save(record, root)
    relay = FakeRelay(
        {
            "peer_session_create": {
                "session_id": OTHER,
                "admitted": False,
                "record": {"started": 1789400999.0, "conversation_name": ""},
            }
        }
    )
    _join(monkeypatch, relay)
    # The sidebar's federated read a moment before the create: the listing the
    # new id cannot be in yet — the catalogue seam, exactly as the producer's
    # own tests inject it.
    from local_operator.session.peer_rows import (
        clear_cache,
        peer_session_row,
        peer_session_rows,
    )
    from tests.unit.session.test_peer_rows import _Catalog, _Facts

    clear_cache()
    peer_session_rows(root, catalog=_Catalog([_Facts(PEER, "build-box", reachable=True)], []))

    response = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": REQUEST_ID, "cwd": str(root), "peer": PEER},
    )
    assert response.status_code == 200, response.text
    assert response.json()["result"]["session_id"] == OTHER

    row = peer_session_row(OTHER, root)
    assert row is not None, "the id the create answered with resolves nowhere locally"
    assert row.locality == "remote" and row.owner_device == PEER
    assert row.owner_device_name == "build-box", "the name comes from this device's records"
    assert row.name == "Untitled conversation" and row.created_at == 1789400999.0
    # The sidebar's next poll already carries it, off the same one cache entry...
    assert [item.id for item in peer_session_rows(root)] == [OTHER]
    # ...and the ONLY wire op this whole cell made was the create itself.
    assert relay.ops() == ["peer_session_create"], relay.ops()


#: "The reply's record carried no ``started`` key at all" for the seed cell below.
_SEED_ABSENT = object()


@pytest.mark.parametrize(
    ("claim", "expected"),
    [
        pytest.param(True, 0.0, id="bool-true"),
        pytest.param(False, 0.0, id="bool-false"),
        pytest.param(None, 0.0, id="null"),
        pytest.param("abc", 0.0, id="garbage-string"),
        pytest.param(_SEED_ABSENT, 0.0, id="absent"),
        pytest.param("1700000000.0", 1700000000.0, id="numeric-string"),
        pytest.param(1789400999.0, 1789400999.0, id="epoch-float"),
    ],
)
@pytest.mark.asyncio
async def test_the_seed_reads_started_exactly_as_the_poll_does(
    mesh_api, monkeypatch: pytest.MonkeyPatch, claim: object, expected: float
) -> None:
    """ONE boundary rule for the claim, on BOTH the seed and the poll (QA round 1, #2044).

    The create reply's ``record`` is a ``local_session_rows``-shaped row, and a
    peer that has not updated yet still answers with the BOOL this side used to
    publish under ``started``. The seed used to hand-roll its own reading while
    the poll's ``PeerRow.from_json`` sent the same claim to its own default —
    two spellings of one rule, which is how an old peer's bool became ``1.0``
    (an epoch second into 1970 the sidebar dates "56y") on one path and
    ``0.0`` on the other. Both now read the claim with ``peer_number``: bools,
    nulls, garbage, negatives and over-long numbers are the no-claim ``0.0``;
    a real epoch passes — including the numeric-string spelling the peer
    boundary documents.
    """
    client, root = mesh_api
    record = network_types.NetworkRecord(
        network_id=NET_ONE, name="home", self_device_id=MINE, self_role="admin"
    )
    record.members.append(
        network_types.MemberRecord(device_id=PEER, name="build-box", role="drive")
    )
    network_store.save(record, root)
    reply_record: dict[str, object] = {"conversation_name": "from an old peer"}
    if claim is not _SEED_ABSENT:
        reply_record["started"] = claim
    relay = FakeRelay(
        {
            "peer_session_create": {
                "session_id": OTHER,
                "admitted": False,
                "record": reply_record,
            }
        }
    )
    _join(monkeypatch, relay)
    from local_operator.session.peer_rows import clear_cache, peer_session_row

    clear_cache()
    response = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": REQUEST_ID, "cwd": str(root), "peer": PEER},
    )
    assert response.status_code == 200, response.text
    row = peer_session_row(OTHER, root)
    assert row is not None, "the seeded id must still resolve"
    assert row.created_at == expected, f"the seed read {claim!r} as {row.created_at!r}"
    assert row.mtime == expected


@pytest.mark.asyncio
async def test_a_name_shaped_peer_still_seeds_the_membership_id(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The seed keys the row by the ID every federated row carries (review NIT-2).

    ``MESH_ID_PATTERN`` admits a plain name and the resolver accepts id-or-name,
    so a create addressed by name must still seed ``owner_device`` as the
    membership's canonical id — not the spelling the request happened to use,
    which nothing else in the row vocabulary writes a device with.
    """
    client, root = mesh_api
    record = network_types.NetworkRecord(
        network_id=NET_ONE, name="home", self_device_id=MINE, self_role="admin"
    )
    record.members.append(
        network_types.MemberRecord(device_id=PEER, name="build-box", role="drive")
    )
    network_store.save(record, root)
    relay = FakeRelay(
        {"peer_session_create": {"session_id": OTHER, "admitted": False, "record": {}}}
    )
    _join(monkeypatch, relay)
    from local_operator.session.peer_rows import clear_cache, peer_session_row

    clear_cache()
    response = await client.post(
        "/v1/desktop/sessions",
        json={"request_id": REQUEST_ID, "cwd": str(root), "peer": "build-box"},
    )
    assert response.status_code == 200, response.text
    row = peer_session_row(OTHER, root)
    assert row is not None
    assert row.owner_device == PEER, "the name must not ride where ids are expected"
    assert row.owner_device_name == "build-box"


# ---------------------------------------------------------------------------
# Transfer: one answer, request_id accepted, unconfirmed is not "nothing changed"
# ---------------------------------------------------------------------------


def _move_result(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "ok": True,
        "session_id": MINE,
        "new_session_id": MINE,
        "mode": "move",
        "from_device": {"device_id": PEER, "name": "build-box"},
        "to_device": {"device_id": PEER, "name": "build-box"},
        "phase": "done",
        "phases": [
            {"phase": "prepared", "at": 1.0},
            {"phase": "handing_off", "at": 2.0},
            {"phase": "committed", "at": 3.0},
            {"phase": "done", "at": 4.0},
        ],
    }
    base.update(overrides)
    return base


@pytest.mark.asyncio
async def test_transfer_answers_one_document_and_accepts_request_id(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``request_id`` is declared, so the body is not refused (Addendum 2, C)."""
    client, _root = mesh_api
    seen: list[dict[str, Any]] = []

    def fake_move(session_id: str, **kwargs: Any) -> dict[str, Any]:
        seen.append({"session_id": session_id, **kwargs})
        return _move_result()

    monkeypatch.setattr("local_operator.network.mobility.request_move", fake_move)
    response = await client.post(
        f"/v1/desktop/sessions/{MINE}/transfer",
        json={"to": PEER, "keep": False, "wait_s": 5, "request_id": REQUEST_ID},
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert [item["phase"] for item in result["phases"]] == [
        "prepared",
        "handing_off",
        "committed",
        "done",
    ]
    assert [item["progress"] for item in result["phases"]] == [0.25, 0.5, 0.75, 1.0]
    assert all(item["peer"] == PEER for item in result["phases"])
    assert result["locality"] == "remote"
    assert result["owner_device"] == PEER
    assert result["source_retired"] is True
    assert result["mode"] == "move"
    assert seen[0]["session_id"] == MINE
    assert seen[0]["to"] == PEER
    assert seen[0]["wait_s"] == 5.0


@pytest.mark.asyncio
async def test_transfer_refusal_is_a_409_with_the_moves_own_sentence(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _root = mesh_api
    sentence = "that session has a turn in flight; let it finish and try again"
    monkeypatch.setattr(
        "local_operator.network.mobility.request_move",
        lambda session_id, **kwargs: {
            "ok": False,
            "code": "busy",
            "message": sentence,
            "session_id": session_id,
            "phase_reached": None,
            "changed": False,
        },
    )
    response = await client.post(f"/v1/desktop/sessions/{MINE}/transfer", json={"to": PEER})
    assert response.status_code == 409, response.text
    # E2a: the refusal is the message envelope now; the sentence rides `text`.
    body = response.json()["detail"]
    assert body["code"] == "busy"
    assert body["text"] == sentence


@pytest.mark.asyncio
async def test_an_unconfirmed_move_is_never_reported_as_nothing_changed(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deadline is a 503 saying the outcome is unknown, and a retry replays it."""
    client, _root = mesh_api
    sentence = "the owner did not finish the move in time; ask for its status"
    monkeypatch.setattr(
        "local_operator.network.mobility.request_move",
        lambda session_id, **kwargs: {
            "ok": False,
            "code": "deadline_exceeded",
            "message": sentence,
            "session_id": session_id,
            "phase_reached": "handing_off",
            "changed": True,
        },
    )
    body = {"to": PEER, "request_id": REQUEST_ID}
    first = await client.post(f"/v1/desktop/sessions/{MINE}/transfer", json=body)
    assert first.status_code == 503, first.text
    # E2a: the refusal is the message envelope now; the sentence rides `text`.
    detail = first.json()["detail"]
    assert detail["code"] == "deadline_exceeded"
    assert detail["text"] == sentence
    second = await client.post(f"/v1/desktop/sessions/{MINE}/transfer", json=body)
    assert second.status_code == 503, second.text


@pytest.mark.asyncio
async def test_a_refused_move_leaves_its_request_id_usable(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A busy refusal moved nothing, so the user's second press must be able to run."""
    client, _root = mesh_api
    calls: list[str] = []

    def fake_move(session_id: str, **kwargs: Any) -> dict[str, Any]:
        calls.append(session_id)
        return {
            "ok": False,
            "code": "busy",
            "message": "busy right now",
            "session_id": session_id,
            "phase_reached": None,
            "changed": False,
        }

    monkeypatch.setattr("local_operator.network.mobility.request_move", fake_move)
    body = {"to": PEER, "request_id": REQUEST_ID}
    assert (
        await client.post(f"/v1/desktop/sessions/{MINE}/transfer", json=body)
    ).status_code == 409
    assert (
        await client.post(f"/v1/desktop/sessions/{MINE}/transfer", json=body)
    ).status_code == 409
    assert len(calls) == 2, "the claim was released, so the retry ran the move again"


@pytest.mark.asyncio
async def test_a_keep_transfer_never_claims_the_source_was_retired(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _root = mesh_api
    monkeypatch.setattr(
        "local_operator.network.mobility.request_move",
        lambda session_id, **kwargs: _move_result(
            mode="keep", new_session_id="d" * 12, to_device={"device_id": "local", "name": ""}
        ),
    )
    response = await client.post(
        f"/v1/desktop/sessions/{MINE}/transfer", json={"to": "local", "keep": True}
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["locality"] == "local"
    assert result["source_retired"] is False
    assert result["new_session_id"] == "d" * 12
    assert result["mode"] == "keep"


# ---------------------------------------------------------------------------
# Archive and delete on a peer
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_archive_on_a_peer_runs_on_the_owner_and_not_here(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, root = mesh_api
    _seed_session(root, OTHER)
    calls: list[dict[str, Any]] = []

    def fake_owner(root_arg: Any, session_id: str) -> tuple[str, str]:
        return PEER, "build-box"

    def fake_lifecycle(root_arg: Any, session_id: str, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"ok": True, "action": "archive", "session_id": session_id, "changed": True}

    monkeypatch.setattr("local_operator.server.utils.desktop_mesh.remote_owner", fake_owner)
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.lifecycle_on_owner", fake_lifecycle
    )
    response = await client.post(f"/v1/desktop/sessions/{OTHER}/archive", json={"archived": True})
    assert response.status_code == 200, response.text
    assert response.json()["result"] == {"session_id": OTHER, "archived": True}
    assert calls == [{"action": "archive", "peer": PEER, "confirmed": False}]
    # NOTHING TOUCHED THIS DEVICE'S OWN ARCHIVE INDEX: the session is not here.
    from local_operator.session.archived import read_archived

    assert OTHER not in read_archived(root)


@pytest.mark.asyncio
async def test_delete_on_a_peer_keeps_the_refusal_shape(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, root = mesh_api
    _seed_session(root, OTHER)
    sentence = "that session has a live runtime; stop it and try again"
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.remote_owner",
        lambda root_arg, sid: (PEER, "build-box"),
    )
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.lifecycle_on_owner",
        lambda root_arg, sid, **kwargs: {
            "ok": False,
            "code": "session_delete_refused",
            "message": sentence,
        },
    )
    response = await client.request(
        "DELETE", f"/v1/desktop/sessions/{OTHER}", json={"confirmed": True}
    )
    assert response.status_code == 409, response.text
    # E2a: the refusal is the message envelope now; the sentence rides `text`.
    body = response.json()["detail"]
    assert body["code"] == "session_delete_refused"
    assert body["text"] == sentence
    assert (root / "sessions" / OTHER).is_dir(), "a refused delete removes nothing"


@pytest.mark.asyncio
async def test_delete_on_a_peer_removes_it_there_and_forgets_it_here(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, root = mesh_api
    _seed_session(root, OTHER)
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.remote_owner",
        lambda root_arg, sid: (PEER, "build-box"),
    )
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.lifecycle_on_owner",
        lambda root_arg, sid, **kwargs: {"ok": True, "action": "delete", "deleted": True},
    )
    response = await client.request(
        "DELETE", f"/v1/desktop/sessions/{OTHER}", json={"confirmed": True}
    )
    assert response.status_code == 200, response.text
    assert response.json()["result"] == {"session_id": OTHER, "deleted": True}
    assert (root / "sessions" / OTHER).is_dir(), "the OWNER deletes it; this device does not"


@pytest.mark.asyncio
async def test_an_unreachable_peers_conversation_refuses_in_the_tuis_own_words(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A visible remote row must not answer "not found" about the user's own chat.

    The row OPENS when the peer can be reached — mesh slice DB2, pinned against
    the pool and the ladder in ``tests/unit/server/test_desktop_remote_open.py``
    and over two real relays in ``tests/unit/network/test_remote_viewer.py``. What
    this cell keeps is the case that STILL refuses, and the point of it is the
    SENTENCE: it is ``remote_open.unreachable_peer_sentence``, the same composer
    the TUI's own pick refuses this exact state with, so one situation is never
    described two ways on two surfaces. The device is looked for only when no
    local directory holds the id, which is why a machine in no network is
    unaffected.
    """
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _join(monkeypatch)
    monkeypatch.setattr(
        # THE SEAM THE LOOKUP ITSELF USES (``remote_open.remote_row_and_silence``),
        # not the rows producer: the decision "is this id a peer's row" is that
        # function's, and a stub one layer down would leave the cache unfilled and
        # the answer come from the ordinary miss path instead. It is the ONE-READ
        # seam (agent review round 1, R-1) — the row and the read's silence come
        # back together — so the stub answers both halves here.
        "local_operator.session.remote_open.remote_row_and_silence",
        # ONLY the peer's id is a peer's row, and it is the UNREACHABLE shape: the
        # second half of this test asserts that an id nobody holds is still the
        # ordinary 404.
        lambda session_id, root=None: (
            (
                _peer_row(
                    id=session_id,
                    reachable=False,
                    unreachable_reason="connect_failed:ConnectionRefusedError",
                )
                if session_id == OTHER
                else None
            ),
            (),
        ),
    )
    response = await client.get(f"/v1/desktop/sessions/{OTHER}")
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "session_is_remote"
    assert "build-box" in detail["text"], detail
    assert "/network doctor build-box" in detail["text"], detail
    assert "ConnectionRefusedError" not in detail["text"], "the raw token reached the user"
    # AND A LOCAL ID IS UNTOUCHED: the ordinary miss is still the ordinary 404.
    missing = await client.get(f"/v1/desktop/sessions/{'f' * 12}")
    assert missing.status_code == 404, missing.text


@pytest.mark.asyncio
async def test_a_local_archive_still_runs_here(mesh_api, monkeypatch: pytest.MonkeyPatch) -> None:
    """The branch is additive: no peer owner ⇒ the existing path, unchanged."""
    client, root = mesh_api
    _seed_session(root, MINE)
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.remote_owner", lambda root_arg, sid: None
    )
    response = await client.post(f"/v1/desktop/sessions/{MINE}/archive", json={"archived": True})
    assert response.status_code == 200, response.text
    from local_operator.session.archived import read_archived

    assert MINE in read_archived(root)


# ---------------------------------------------------------------------------
# A peer's read receipt, pin and claim: the state lives on the OWNER
# ---------------------------------------------------------------------------


def _publish_receipt(root: Path, session_id: str) -> str:
    """One completion in ``root``'s own attention store, returning its token."""
    token = str(uuid.uuid4())
    AttentionStore(root / "attention.db").publish(
        f"session/{session_id}", token, "anchor-1", "complete"
    )
    return token


def test_receipt_on_owner_speaks_the_session_receipt_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``receipt_on_owner`` asks THIS device's relay for ``session_receipt``.

    The fields are the family's — the id, the completion token, and the owner the
    caller resolved — and the relay's answer comes back as the family's dict,
    which is what the route maps to a status.
    """
    from local_operator.server.utils import desktop_mesh as desktop_mesh_utils

    relay = FakeRelay(
        {"session_receipt": {"ok": True, "session_id": OTHER, "state": {"unseen": False}}}
    )
    _join(monkeypatch, relay)
    result = desktop_mesh_utils.receipt_on_owner(tmp_path, OTHER, token=REQUEST_ID, peer=PEER)
    assert relay.calls == [
        ("session_receipt", {"session_id": OTHER, "token": REQUEST_ID, "peer": PEER})
    ]
    assert result == {"ok": True, "session_id": OTHER, "state": {"unseen": False}}


@pytest.mark.asyncio
@pytest.mark.parametrize("human", [False, True])
async def test_a_peers_read_receipt_is_cleared_on_the_owner(
    mesh_api, monkeypatch: pytest.MonkeyPatch, human: bool
) -> None:
    """A peer-owned id forwards to the owner and answers the local success shape.

    The operator-reported defect: this route's cold local path raised KeyError for
    a peer's row and the shared ladder answered 404 about a conversation the user
    could see. With an owner resolved, the receipt is written THERE — on the
    owner's own attention store — and the reply is the owner's own state.
    """
    client, root = mesh_api
    calls: list[dict[str, Any]] = []
    state = {
        "conversation_id": f"session/{OTHER}",
        "completion_token": REQUEST_ID,
        "anchor_id": "anchor-1",
        "kind": "complete",
        "unseen": False,
        "revision": [1, 1],
    }
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.remote_owner",
        lambda root_arg, sid: (PEER, "build-box"),
    )

    def fake_receipt(
        root_arg: Any, session_id: str, *, token: str, peer: str, human: bool = False
    ) -> dict[str, Any]:
        calls.append({"session_id": session_id, "token": token, "peer": peer, "human": human})
        return {"ok": True, "session_id": session_id, "state": state}

    monkeypatch.setattr("local_operator.server.utils.desktop_mesh.receipt_on_owner", fake_receipt)
    body: dict[str, Any] = {"completion_token": REQUEST_ID}
    if human:
        body["human"] = True
    response = await client.post(f"/v1/desktop/sessions/{OTHER}/seen", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["result"] == {**state, "supported": None, "human_unread": None}
    assert calls == [{"session_id": OTHER, "token": REQUEST_ID, "peer": PEER, "human": human}]
    # NOTHING WAS WRITTEN HERE: the row is not this device's to clear.
    assert not (root / "sessions" / OTHER).is_dir()


@pytest.mark.asyncio
async def test_a_local_read_receipt_still_runs_here(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The branch is additive: no peer owner ⇒ the existing cold path, byte for byte.

    The response is compared against a literal built from the store's own answer,
    and the forward seam is armed to FAIL if it is called: a local id must not pay
    a relay hop (the owner lookup is cache-first and reads no relay for a local
    id).
    """
    client, root = mesh_api
    _seed_session(root, MINE)
    token = _publish_receipt(root, MINE)
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.receipt_on_owner",
        lambda *a, **k: pytest.fail("a local id must not be forwarded"),
    )
    response = await client.post(
        f"/v1/desktop/sessions/{MINE}/seen", json={"completion_token": token}
    )
    assert response.status_code == 200, response.text
    state = AttentionStore(root / "attention.db").state(f"session/{MINE}")
    assert state["unseen"] is False, state
    assert response.json() == {
        "status": 200,
        "message": "Desktop session result.",
        "result": {
            "conversation_id": state["conversation_id"],
            "completion_token": state["completion_token"],
            "anchor_id": state["anchor_id"],
            "kind": state["kind"],
            "unseen": False,
            "revision": state["revision"],
            "human_unread": None,
            "supported": None,
        },
    }, response.text


@pytest.mark.asyncio
async def test_an_unreachable_owner_answers_in_words_not_the_shared_404(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An undeliverable receipt names the device, then points at the doctor."""
    client, _root = mesh_api
    sentence = "build-box is unreachable (no answer on its link); nothing was changed"
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.remote_owner",
        lambda root_arg, sid: (PEER, "build-box"),
    )
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.receipt_on_owner",
        lambda *a, **k: {"ok": False, "code": "unreachable", "message": sentence},
    )
    response = await client.post(
        f"/v1/desktop/sessions/{OTHER}/seen", json={"completion_token": REQUEST_ID}
    )
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "session_is_remote", detail
    assert detail["cause"] == "unreachable", detail
    # The clause names the device once and the doctor command once — the failed
    # dial's own sentence ("…is unreachable…; nothing was changed") is NOT
    # appended, because it restated both facts (design round 1, D2).
    assert detail["text"].count("build-box") == 2, detail
    assert "could not be cleared there right now" in detail["text"], detail
    assert "/network doctor build-box diagnoses the link" in detail["text"], detail
    assert "nothing was changed" not in detail["text"], detail
    assert "not found" not in detail["text"], detail


@pytest.mark.asyncio
async def test_a_forwarded_receipt_verdict_keeps_the_local_answer(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner's stale/unknown token verdicts are re-raised as the LOCAL exceptions.

    One condition gets one answer on both paths: a renderer's re-arm keys on
    ``superseded_completion_token``, and the store's unknown-token 409 keeps its
    exact local body (a bare sentence) instead of being reframed as reachability.
    """
    client, _root = mesh_api
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.remote_owner",
        lambda root_arg, sid: (PEER, "build-box"),
    )
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.receipt_on_owner",
        lambda *a, **k: {
            "ok": False,
            "code": "superseded_completion_token",
            "message": "completion token superseded by a newer completion; "
            "acknowledge the conversation's current token",
        },
    )
    superseded = await client.post(
        f"/v1/desktop/sessions/{OTHER}/seen", json={"completion_token": REQUEST_ID}
    )
    assert superseded.status_code == 409, superseded.text
    assert superseded.json()["detail"]["code"] == "superseded_completion_token", superseded.text
    assert "current token" in superseded.json()["detail"]["text"], superseded.text

    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.receipt_on_owner",
        lambda *a, **k: {
            "ok": False,
            "code": "unknown_completion_token",
            "message": "unknown completion token",
        },
    )
    unknown = await client.post(
        f"/v1/desktop/sessions/{OTHER}/seen", json={"completion_token": REQUEST_ID}
    )
    assert unknown.status_code == 409, unknown.text
    assert unknown.json()["detail"] == "unknown completion token", unknown.text


@pytest.mark.asyncio
async def test_a_build_behind_owner_answers_the_update_sentence(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The operator-hit copy: an owner older than the receipt op must not echo its
    raw refusal into the user's sentence.

    The stubbed answer is verbatim what the owner's authoriser sends an op it does
    not dispatch — the sentence the operator met live, internal op name and all.
    The composed sentence keeps the family's clause, says why it did not clear (an
    older build) and the one fact that changes the outcome (it clears when that
    device updates); the op name, the authoriser's words and the "/network doctor"
    pointer — which diagnoses a link, not a build — stay out.
    """
    client, _root = mesh_api
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.remote_owner",
        lambda root_arg, sid: (PEER, "build-box"),
    )
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.receipt_on_owner",
        lambda *a, **k: {
            "ok": False,
            "code": "refused",
            "message": "'net_session_receipt' is not an operation this build dispatches",
            "session_id": OTHER,
        },
    )
    response = await client.post(
        f"/v1/desktop/sessions/{OTHER}/seen", json={"completion_token": REQUEST_ID}
    )
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert set(detail) == {"code", "cause", "params", "text"}, detail
    assert detail["code"] == "session_is_remote", detail
    assert detail["cause"] == "owner_build_behind", detail
    assert detail["text"] == (
        f"The unread mark for {OTHER} lives on build-box, and it could not be cleared "
        "there right now: build-box runs an older build, and the mark clears when "
        "that device updates."
    ), detail
    # The raw refusal is OUT: no internal op name, no authoriser wording.
    assert "net_session_receipt" not in detail["text"], detail
    assert "not an operation" not in detail["text"], detail
    # Named once per clause, as its siblings are.
    assert detail["text"].count("build-box") == 2, detail


def test_the_build_behind_sentence_is_the_authorizers_own_unknown_op_refusal() -> None:
    """The classifier keys on a SENTENCE, so the sentence is pinned to its producer.

    ``_remote_receipt`` recognises a build-skewed owner by the fixed phrase in the
    refusal ``Authorizer.check`` gives an op this build does not dispatch, and the
    cell above feeds that phrase back in. This cell asks the REAL chokepoint — with
    the receipt op removed from its tables, which is exactly what a build predating
    the op lacks — and requires the sentence verbatim, so a reworded refusal reddens
    HERE rather than letting the route silently re-embed the raw copy.
    """
    from local_operator.network import authorizer as az
    from local_operator.network import types as net_types

    class _State(az.NetworkState):
        def network(self, network_id: str) -> net_types.NetworkRecord:
            return net_types.NetworkRecord(network_id=network_id, name="home-net", epoch=1)

        def local_session_ids(self) -> set[str]:
            return set()

    class _Audit:
        def record(self, event: Any) -> None:
            pass

    auth = az.Authorizer(_State(), _Audit())
    context = net_types.LinkContext(
        link_id="l1",
        device_id="d_" + "b" * 32,
        instance_id="i_1",
        network_id="n_" + "0" * 24,
        epoch=1,
        capabilities=frozenset({"view"}),
        phase="member",
        peer_addr="127.0.0.1:1",
    )
    # POPPED, NOT REBOUND: the authoriser holds the same dict the rest of the build
    # reads, so removing the entry is exactly what an older build's table lacks.
    saved = net_types.OP_CAPABILITY.pop("net_session_receipt")
    try:
        with pytest.raises(net_types.Refusal) as excinfo:
            auth.check(context, {"op": "net_session_receipt", "req": 1})
    finally:
        net_types.OP_CAPABILITY["net_session_receipt"] = saved
    assert excinfo.value.code == "unknown_op", excinfo.value
    assert excinfo.value.sentence == (
        "'net_session_receipt' is not an operation this build dispatches"
    ), excinfo.value.sentence


@pytest.mark.asyncio
async def test_a_refusing_owner_keeps_its_sentence_beside_the_refused_cause(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other refusal classes keep their copy byte for byte; only the cause is new.

    A refusal that is NOT the build-skew class still crosses as the owner's own
    sentence, joined onto the family's clause (never ".."), and the 409 gains only
    the discriminator a client branches on.
    """
    client, _root = mesh_api
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.remote_owner",
        lambda root_arg, sid: (PEER, "build-box"),
    )
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.receipt_on_owner",
        lambda *a, **k: {
            "ok": False,
            "code": "refused",
            "message": "build-box did not clear it.",
            "session_id": OTHER,
        },
    )
    response = await client.post(
        f"/v1/desktop/sessions/{OTHER}/seen", json={"completion_token": REQUEST_ID}
    )
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "session_is_remote", detail
    assert detail["cause"] == "refused", detail
    # The owner's trailing period is joined once, exactly as before this change.
    assert detail["text"] == (
        f"The unread mark for {OTHER} lives on build-box, and it could not be cleared "
        "there right now: build-box did not clear it."
    ), detail


@pytest.mark.asyncio
async def test_a_peers_pin_is_refused_in_words_not_a_404(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pin lives on the owner; forwarding is deferred, so the answer is a 409.

    Not the shared 404 (a lie about a row on the user's screen) and not a silent
    200-no-op (a lie about the write): the state names the device it lives on.
    """
    client, _root = mesh_api
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.remote_owner",
        lambda root_arg, sid: (PEER, "build-box"),
    )
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_sessions.DesktopSessions.set_pin",
        lambda *_a, **_k: pytest.fail("a peer's pin must not reach the local store"),
    )
    response = await client.post(f"/v1/desktop/sessions/{OTHER}/pin", json={"pinned": True})
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "session_is_remote", detail
    assert "build-box" in detail["text"] and "pin" in detail["text"], detail


@pytest.mark.asyncio
async def test_a_local_pin_still_runs_here(mesh_api, monkeypatch: pytest.MonkeyPatch) -> None:
    """No peer owner ⇒ the existing write, unchanged."""
    client, root = mesh_api
    _seed_session(root, MINE)
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.remote_owner", lambda root_arg, sid: None
    )
    response = await client.post(f"/v1/desktop/sessions/{MINE}/pin", json={"pinned": True})
    assert response.status_code == 200, response.text
    assert response.json()["result"] == {"session_id": MINE, "pinned": True}


@pytest.mark.asyncio
async def test_a_peers_delivery_claim_is_refused_in_words_not_a_404(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same rule for the banner claim: the watermark lives on the owner."""
    client, root = mesh_api
    _seed_session(root, MINE)
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_mesh.remote_owner",
        lambda root_arg, sid: (PEER, "build-box") if sid == OTHER else None,
    )

    async def refuse_peer(self: Any, session_id: str, token: str) -> bool:
        if session_id == OTHER:
            pytest.fail("a peer's claim must not reach the local store")
        return False

    monkeypatch.setattr(
        "local_operator.server.utils.desktop_sessions.DesktopSessions.claim_notification",
        refuse_peer,
    )
    blocked = await client.post(
        f"/v1/desktop/sessions/{OTHER}/notified", json={"completion_token": REQUEST_ID}
    )
    assert blocked.status_code == 409, blocked.text
    detail = blocked.json()["detail"]
    assert detail["code"] == "session_is_remote", detail
    assert "build-box" in detail["text"] and "notification" in detail["text"], detail

    # AND A LOCAL CLAIM STILL RUNS: an unknown token on a local session answers
    # the ordinary false rather than a refusal.
    local = await client.post(
        f"/v1/desktop/sessions/{MINE}/notified", json={"completion_token": REQUEST_ID}
    )
    assert local.status_code == 200, local.text
    assert local.json()["result"] == {"claimed": False}, local.text


# ---------------------------------------------------------------------------
# Tombstones are not devices (2026-10-21, damian-mesh "2 devices" for one peer)
# ---------------------------------------------------------------------------

#: The OLD identity of a machine that re-joined: removed, lifecycle expired, and
#: carrying the SAME name and endpoints as the live identity that replaced it —
#: the shape measured on the operator's damian-mesh record.
REJOINED_OLD = "d_" + "7" * 32
REJOINED_NEW = "d_" + "6" * 32
REJOINED_ENDPOINTS = ["99.79.190.164:4097", "172.31.22.23:4097"]


def _rejoined_record(root: Path, *, self_removed: bool = False) -> None:
    record = network_types.NetworkRecord(
        network_id=NET_ONE, name="damian-mesh", self_device_id=PEER, self_role="admin"
    )
    record.members.append(
        network_types.MemberRecord(
            device_id=PEER,
            name="mine",
            role="admin",
            capabilities=["admin"],
            removed_at=1792428000.0 if self_removed else None,
            lifecycle="expired" if self_removed else "active",
        )
    )
    record.members.append(
        network_types.MemberRecord(
            device_id=REJOINED_OLD,
            name="cloud-node-1",
            capabilities=["list", "drive"],
            endpoints=list(REJOINED_ENDPOINTS),
            removed_at=1792428275.1,
            removed_by=PEER,
            lifecycle="expired",
        )
    )
    record.members.append(
        network_types.MemberRecord(
            device_id=REJOINED_NEW,
            name="cloud-node-1",
            capabilities=["list", "drive"],
            endpoints=list(REJOINED_ENDPOINTS),
        )
    )
    record.removed_ids.append(REJOINED_OLD)
    network_store.save(record, root)


def _relay_detail(network: str = "", **_fields: Any) -> dict[str, Any]:
    """``net_show`` as the relay answers it: EVERY row, tombstones included."""
    record = network_store.load(network)
    return {
        "network_id": record.network_id,
        "name": record.name,
        "epoch": record.epoch,
        "trust": record.trust,
        "members_detail": [
            {
                "device_id": member.device_id,
                "name": member.name,
                "lifecycle": member.lifecycle,
                "role": member.role,
                "capabilities": list(member.capabilities),
                "endpoints": list(member.endpoints),
                "active": member.active,
                "suspect": member.suspect,
            }
            for member in record.members
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("relay_up", [True, False], ids=["relay", "no-relay"])
async def test_networks_drop_a_rejoined_devices_tombstone(
    mesh_api, monkeypatch: pytest.MonkeyPatch, relay_up: bool
) -> None:
    """A machine that re-joined under a new id is ONE device, on both read paths.

    The picker heads its section with ``members.length - 1`` and draws a row per
    member, so the expired old identity was a second ``cloud-node-1`` reading
    "unreachable" — this is the route that fed it.
    """
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _rejoined_record(root)
    if relay_up:
        _join(
            monkeypatch,
            FakeRelay(
                {
                    # The relay's peer table is already active-only (`peer_status`).
                    "net_peer_ls": [
                        {
                            "device_id": REJOINED_NEW,
                            "name": "cloud-node-1",
                            "network_id": NET_ONE,
                            "reachable": True,
                            "reason": "",
                        }
                    ],
                    "net_show": _relay_detail,
                }
            ),
        )
    else:
        monkeypatch.setattr(network_store, "find_own_relay", lambda root=None: None)
    result = (await client.get("/v1/desktop/networks")).json()["result"]
    members = result["networks"][0]["members"]
    assert sorted(member["device_id"] for member in members) == sorted([PEER, REJOINED_NEW])
    assert [member["name"] for member in members].count("cloud-node-1") == 1
    assert all(member["active"] for member in members)


@pytest.mark.asyncio
async def test_networks_keep_this_devices_own_revoked_row(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A device removed by another member still sees where it stands."""
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _rejoined_record(root, self_removed=True)
    monkeypatch.setattr(network_store, "find_own_relay", lambda root=None: None)
    result = (await client.get("/v1/desktop/networks")).json()["result"]
    self_row = _member(result["networks"][0], PEER)
    assert self_row["active"] is False
    assert REJOINED_OLD not in {m["device_id"] for m in result["networks"][0]["members"]}


def _revocation_record(root: Path, gone: network_types.MemberRecord) -> None:
    """Self + one live peer + ``gone``, removed: a revocation with no re-join twin."""
    record = network_types.NetworkRecord(
        network_id=NET_ONE, name="home", self_device_id=PEER, self_role="admin"
    )
    record.members.append(
        network_types.MemberRecord(
            device_id=PEER, name="mine", role="admin", capabilities=["admin"]
        )
    )
    record.members.append(
        network_types.MemberRecord(
            device_id=REJOINED_NEW,
            name="cloud-node-1",
            capabilities=["list", "drive"],
            endpoints=["127.0.0.1:4097", "10.0.0.5:4097"],
        )
    )
    record.members.append(gone)
    record.removed_ids.append(gone.device_id)
    network_store.save(record, root)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "endpoints", "kept"),
    [
        # A plain revocation: nothing in common with any active member. The Mesh tab
        # draws it as revoked (dashed edge, "· 1 revoked"), so it must stay on the wire.
        ("old-laptop", ["10.0.0.9:4097"], True),
        # Loopback names no machine: every relay can advertise it.
        ("old-laptop", ["127.0.0.1:4097"], True),
        # Renamed on re-join, same routable address: still the same machine.
        ("cloud-node-old", ["10.0.0.5:4097"], False),
        # Same name, case and padding aside: the re-join signature.
        (" Cloud-Node-1 ", [], False),
    ],
    ids=["plain-revocation", "loopback-only-overlap", "shared-endpoint", "same-name"],
)
async def test_networks_keep_a_revocation_and_drop_only_a_superseded_tombstone(
    mesh_api, monkeypatch: pytest.MonkeyPatch, name: str, endpoints: list[str], kept: bool
) -> None:
    client, root = mesh_api
    (root / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _revocation_record(
        root,
        network_types.MemberRecord(
            device_id=REJOINED_OLD,
            name=name,
            capabilities=["list", "drive"],
            endpoints=endpoints,
            removed_at=1792428275.1,
            removed_by=PEER,
            lifecycle="expired",
        ),
    )
    monkeypatch.setattr(network_store, "find_own_relay", lambda root=None: None)
    result = (await client.get("/v1/desktop/networks")).json()["result"]
    by_id = {member["device_id"]: member for member in result["networks"][0]["members"]}
    assert (REJOINED_OLD in by_id) is kept, by_id
    if kept:
        assert by_id[REJOINED_OLD]["active"] is False, "a revocation is marked, not hidden"
    assert by_id[REJOINED_NEW]["active"] is True


def test_a_remote_rows_binding_is_the_owners_answer_and_absence_is_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sidebar's team badge reads ``binding.team``, so a remote row must carry it.

    Operator report, 2026-10-21: this projection hardcoded ``None``/``None`` for
    every remote row, so a session running under a team on a peer drew no team
    badge while the same session held locally drew one. The owner's claim now
    rides (``SessionRow.team``/``agent``); a row with no claim — an older peer —
    is the same ``None`` as before, never a guessed team.
    """
    from local_operator.server.utils.desktop_mesh import remote_session_rows
    from local_operator.session import peer_rows as peer_rows_mod

    (tmp_path / "network" / "networks").mkdir(parents=True, exist_ok=True)
    teamed = SessionRow(OTHER, 1789400000.0, "under a team", team="lopdev")
    agented = SessionRow("c" * 12, 1789400000.0, "under an agent", agent="coder")
    older = SessionRow("d" * 12, 1789400000.0, "older peer")
    monkeypatch.setattr(
        peer_rows_mod, "peer_session_rows", lambda root=None, **kwargs: (teamed, agented, older)
    )

    rows = remote_session_rows(tmp_path, pins=set())

    assert rows[0]["binding"] == {"agent": None, "team": "lopdev"}
    assert rows[1]["binding"] == {"agent": "coder", "team": None}
    assert rows[2]["binding"] == {"agent": None, "team": None}


def test_a_remote_rows_binding_carries_the_owners_team_attachment_and_omits_no_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``binding.team_attached`` is the owner's verdict; absence is an older owner.

    Operator decision, 2026-12-07: a remote session that dropped its team when
    the head edited the definition must show it. The owner keeps the team's NAME
    after a refused restore, so ``binding.team`` alone painted a detached worker
    as attached. Through the real wire parse (``PeerRow.from_json`` →
    ``peer_session_rows`` → this projection): a reporting owner's ``false`` and
    ``true`` reach the app; an owner that sent no key, or a non-bool, yields a
    ``binding`` byte-identical to today's (the key omitted, never ``null``).
    """
    from local_operator.network.projection import PeerFacts, PeerRow
    from local_operator.server.utils.desktop_mesh import remote_session_rows
    from local_operator.session import peer_rows as peer_rows_mod

    (tmp_path / "network" / "networks").mkdir(parents=True, exist_ok=True)
    facts = PeerFacts(device_id=PEER, name="build-box", reachable=True)

    class _Catalog:
        def __init__(self, rows: list[Any]) -> None:
            self._rows = rows

        def peers(self) -> list[Any]:
            return [facts]

        def rows(self) -> list[Any]:
            return list(self._rows)

    def wire(session_id: str, binding: dict[str, Any] | None) -> PeerRow:
        data: dict[str, Any] = {"session_id": session_id, "state": "live"}
        if binding is not None:
            data["binding"] = binding
        return PeerRow.from_json(data, device_id=PEER, device_name="build-box")

    catalogue = _Catalog(
        [
            wire("a" * 12, {"team": "lopdev", "agent": None, "team_attached": False}),
            wire("b" * 12, {"team": "lopdev", "agent": None, "team_attached": True}),
            wire("c" * 12, {"team": "lopdev", "agent": None}),
            wire("e" * 12, {"team": "lopdev", "agent": None, "team_attached": "yes"}),
            wire("f" * 12, {"team": None, "agent": "coder", "team_attached": True}),
            wire("1" * 12, None),
        ]
    )
    real = peer_rows_mod.peer_session_rows
    monkeypatch.setattr(
        peer_rows_mod,
        "peer_session_rows",
        lambda root=None, **kwargs: real(None, catalog=catalogue, ttl_s=0),
    )

    by_id = {row["id"]: row["binding"] for row in remote_session_rows(tmp_path, pins=set())}

    assert by_id["a" * 12] == {"agent": None, "team": "lopdev", "team_attached": False}
    assert by_id["b" * 12] == {"agent": None, "team": "lopdev", "team_attached": True}
    # An older owner (no key) and a malformed claim read exactly as today.
    assert by_id["c" * 12] == {"agent": None, "team": "lopdev"}
    assert by_id["e" * 12] == {"agent": None, "team": "lopdev"}
    # A claim with no team to be about is no claim.
    assert by_id["f" * 12] == {"agent": "coder", "team": None}
    assert by_id["1" * 12] == {"agent": None, "team": None}


def test_a_peer_create_names_its_level_in_both_spellings_for_an_older_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chosen level must survive an owner that has not upgraded.

    Operator report, 2026-10-21 (``Max`` showed as ``High`` on a remote
    session): the owner's ``set_model`` hop read only ``model["effort"]`` while
    this function forwards the route's ``reasoning_effort``, so every desktop
    level was dropped on the peer. The owner now reads both, but a peer on an
    older build reads only the legacy key, so the frame carries it as well. A
    level-less pick stays level-less (no key is invented).
    """
    from local_operator.server.utils import desktop_mesh

    sent: list[dict[str, Any]] = []
    monkeypatch.setattr(
        desktop_mesh,
        "_call",
        lambda root, op, **fields: sent.append(fields) or {"session_id": OTHER},
    )
    monkeypatch.setattr(
        "local_operator.session_factory.saved_tool_approval_is_auto", lambda root: False
    )

    chosen = {"provider": "deepseek", "model_id": "deepseek-flash", "reasoning_effort": "max"}
    desktop_mesh.create_on_peer(tmp_path, PEER, model=chosen)
    desktop_mesh.create_on_peer(
        tmp_path, PEER, model={"provider": "deepseek", "model_id": "deepseek-flash"}
    )

    assert sent[0]["model"] == {**chosen, "effort": "max"}
    assert chosen == {
        "provider": "deepseek",
        "model_id": "deepseek-flash",
        "reasoning_effort": "max",
    }, "the caller's dict is not mutated"
    assert "effort" not in sent[1]["model"]


def test_a_remote_row_carries_the_background_work_fact(tmp_path: Path, monkeypatch) -> None:
    """Remote rows ship the same orthogonal Running fact the local half does (2026-11-07).

    Through the real projection: a peer's wire row is parsed by
    ``PeerRow.from_json`` (which nulls a stale peer's counts) and its counts land
    on the ``SessionRow`` the desktop list projects, where
    ``SessionRow.background_work`` derives the flag. The mesh lane reported the
    same symptom as the local one — an ``attached`` remote parent with a child
    running read as not-Running.
    """
    from local_operator.network.projection import PeerRow
    from local_operator.server.utils.desktop_mesh import remote_session_rows
    from local_operator.session import peer_rows as peer_rows_mod

    (tmp_path / "network" / "networks").mkdir(parents=True, exist_ok=True)

    def projected(state: str, **counts: Any) -> SessionRow:
        peer = PeerRow.from_json(
            {"session_id": OTHER, "state": state, "detached": False, **counts}, device_id=PEER
        )
        return _peer_row(
            live_state="attached",
            waiting_on=peer.waiting_on,
            jobs_running=peer.jobs_running,
            subagents_running=peer.subagents_running,
            subagents_queued=peer.subagents_queued,
        )

    def listed(row: SessionRow) -> dict[str, Any]:
        monkeypatch.setattr(peer_rows_mod, "peer_session_rows", lambda root=None, **kw: (row,))
        return remote_session_rows(tmp_path, pins=set())[0]

    working = listed(projected("live", subagents_running=1, jobs_running=1))
    assert working["status"]["code"] == "attached"
    assert (working["subagents_running"], working["jobs_running"]) == (1, 1)
    assert working["background_work"] is True

    finished = listed(projected("live", subagents_running=0, jobs_running=0))
    assert finished["background_work"] is False

    # A stale peer's counts are nulled by the projection: never a claim.
    stale = listed(projected("stale", subagents_running=3))
    assert stale["subagents_running"] is None
    assert stale["background_work"] is False


# ---------------------------------------------------------------------------
# The working-set gate (docs/design/move-working-set.md §11.1)
# ---------------------------------------------------------------------------

_WORKING_SET: dict[str, Any] = {
    "version": 1,
    "scope_digest": "sha256:" + "c" * 64,
    "state": "preflight",
    "carries_files": False,
    "destination": {"device_id": PEER, "name": "peer"},
    "totals": {"worktrees": 1, "unpushed_commits": 1, "dirty_files": 2, "bytes": 10},
    "worktrees": [
        {"path": "~/proj/.worktrees/feat", "repo": "~/proj", "head": "0", "state": "planned"}
    ],
    "excluded": [],
    "left_behind": [],
}


@pytest.mark.asyncio
async def test_the_preflight_route_returns_the_owners_manifest_and_moves_nothing(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _root = mesh_api
    seen: list[dict[str, Any]] = []

    def fake_move(session_id: str, **kwargs: Any) -> dict[str, Any]:
        seen.append({"session_id": session_id, **kwargs})
        return {
            "ok": True,
            "dry_run": True,
            "session_id": session_id,
            "confirmation_required": True,
            "working_set": _WORKING_SET,
        }

    monkeypatch.setattr("local_operator.network.mobility.request_move", fake_move)
    response = await client.post(
        f"/v1/desktop/sessions/{MINE}/transfer/preflight", json={"to": PEER}
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result == {
        "session_id": MINE,
        "confirmation_required": True,
        "working_set": _WORKING_SET,
    }
    assert seen[0]["dry_run"] is True and seen[0]["to"] == PEER


@pytest.mark.asyncio
async def test_the_transfer_forwards_consent_and_a_gate_refusal_carries_the_manifest(
    mesh_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _root = mesh_api
    seen: list[dict[str, Any]] = []

    def fake_move(session_id: str, **kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs)
        return {
            "ok": False,
            "code": "working_set_changed",
            "message": "the working files changed since they were confirmed",
            "session_id": session_id,
            "phase_reached": None,
            "changed": False,
            "working_set": _WORKING_SET,
        }

    monkeypatch.setattr("local_operator.network.mobility.request_move", fake_move)
    digest = "sha256:" + "d" * 64
    response = await client.post(
        f"/v1/desktop/sessions/{MINE}/transfer",
        json={"to": PEER, "confirm_working_set": digest},
    )
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "working_set_changed"
    assert detail["working_set"] == _WORKING_SET
    # QA round 1, Q-3: the desktop text names no CLI flag; the dialog renders its own
    # remedy from ``code`` + ``working_set``.
    assert "--" not in detail["text"], detail["text"]
    assert "peer" in detail["text"] and "nothing was moved" in detail["text"]
    assert seen[0]["confirm_working_set"] == digest
    assert seen[0]["without_working_set"] is False


@pytest.mark.asyncio
async def test_v1_transfer_has_no_history_secret_opt_in(mesh_api) -> None:
    """Security ruling 2026-11-18: the field does not exist; sending it is a 422."""
    client, _root = mesh_api
    response = await client.post(
        f"/v1/desktop/sessions/{MINE}/transfer",
        json={"to": PEER, "include_history_secrets": True},
    )
    assert response.status_code == 422, response.text


def test_the_desktop_receipt_carries_the_arrival_engagement() -> None:
    """PR #4241 round 1: the dialog could not say an ACTIVE conversation resumed on
    the destination with a note, because ``transfer_receipt`` dropped the block."""
    from local_operator.server.models.desktop_mesh import TransferReceipt
    from local_operator.server.utils.desktop_mesh import transfer_receipt

    engagement = {
        "engaged": True,
        "detail": "runtime joining",
        "session_id": MINE,
        "reason": "active",
        "arrival_note": "delivered",
    }
    result = {
        "ok": True,
        "mode": "move",
        "state": "completed",
        "to_device": {"device_id": PEER, "name": "peer"},
        "phases": [{"phase": "done"}],
        "engagement": engagement,
    }

    receipt = transfer_receipt(result, session_id=MINE, keep=False, to=PEER)

    assert receipt["engagement"] == engagement
    assert TransferReceipt(**receipt).engagement == engagement
    cold = transfer_receipt({**result, "engagement": None}, session_id=MINE, keep=False, to=PEER)
    assert cold["engagement"] is None
    # No request record on a recall-shaped result; the offload's is passed verbatim.
    assert receipt["resume_requested"] is None
    requested = {"reason": "active", "session_id": MINE}
    offload = transfer_receipt(
        {**result, "engagement": None, "resume_requested": requested},
        session_id=MINE,
        keep=False,
        to=PEER,
    )
    assert offload["resume_requested"] == requested
    assert TransferReceipt(**offload).resume_requested == requested


# ---------------------------------------------------------------------------
# Phase 5 WS1: dedicated mesh executor, decoupled local list cache, SWR peers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mesh_route_dispatches_on_dedicated_mesh_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``routes/desktop_mesh.py::_mesh`` runs blocking relay reads on ``lop-io-mesh``."""
    from local_operator.server.utils.executors import ServerExecutors

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", DESKTOP_TOKEN)
    (tmp_path / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _record(tmp_path, NET_ONE, "home", members=2)

    observed_threads: list[str] = []

    def spy_catalogue(root: Path) -> dict[str, Any]:
        observed_threads.append(threading.current_thread().name)
        return {"peers": []}

    monkeypatch.setattr(desktop_mesh, "peer_catalogue", spy_catalogue)

    executors = ServerExecutors(interactive_workers=2, background_workers=1, mesh_workers=2)
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.state.executors = executors
    app.include_router(desktop_mesh.router)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {DESKTOP_TOKEN}"},
        ) as client:
            response = await client.get("/v1/desktop/peers")
        assert response.status_code == 200, response.text
        assert len(observed_threads) == 1
        assert observed_threads[0].startswith("lop-io-mesh"), observed_threads
    finally:
        executors.shutdown(wait=True)
        assert executors.closed is True


@pytest.mark.asyncio
async def test_include_peers_reuses_local_list_page_cache_from_non_peer_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``include_peers=True`` reuses the validated local cache populated by ``False``."""
    from local_operator.server.utils import desktop_sessions as ds_mod
    from local_operator.server.utils.executors import ServerExecutors
    from local_operator.session import peer_rows

    (tmp_path / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _seed_session(tmp_path, MINE, name="local one")
    _join(monkeypatch)

    peer_rows.clear_cache()
    # Pre-seed peer listing snapshot so no relay dial is needed.
    peer_rows._CACHE[str(tmp_path)] = peer_rows.ListingSnapshot(
        started=time.monotonic(),
        rows=(_peer_row(),),
        unanswered=(),
        read_at_ms=int(time.time() * 1000),
    )

    real_cat = ds_mod.catalogue_page
    cat_calls = 0
    pin_calls = 0

    def counting_cat(*args: Any, **kwargs: Any) -> Any:
        nonlocal cat_calls
        cat_calls += 1
        return real_cat(*args, **kwargs)

    def counting_pins(root: Path) -> list[str]:
        nonlocal pin_calls
        pin_calls += 1
        return [MINE, OTHER]

    monkeypatch.setattr(ds_mod, "catalogue_page", counting_cat)
    monkeypatch.setattr(ds_mod, "read_pins", counting_pins)

    executors = ServerExecutors(interactive_workers=2, mesh_workers=2)
    pool = DesktopSessions(tmp_path, executors=executors)
    try:
        plain = await pool.list(50, include_peers=False)
        assert cat_calls == 1
        assert pin_calls == 1
        assert [row["id"] for row in plain.rows] == [MINE]
        assert plain.remote == []

        with_peers = await pool.list(50, include_peers=True)
        assert cat_calls == 1, "include_peers=True must reuse local cache with 0 extra scans"
        assert pin_calls == 1, "include_peers=True must reuse cached local pins snapshot"
        assert [row["id"] for row in with_peers.rows] == [MINE]
        assert [row["id"] for row in with_peers.remote] == [OTHER]
        # Remote pin state comes from the cached local pin snapshot.
        assert with_peers.remote[0]["pinned"] is True
    finally:
        await pool.close()
        executors.shutdown(wait=True)
        peer_rows.clear_cache()


@pytest.mark.asyncio
async def test_include_peers_stale_while_revalidate_never_blocks_and_refreshes_on_mesh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stale peer cache returns immediately and refreshes off-path on ``lop-io-mesh``."""
    from local_operator.server.utils.executors import ServerExecutors
    from local_operator.session import peer_rows

    (tmp_path / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _seed_session(tmp_path, MINE, name="local one")
    _join(monkeypatch)
    peer_rows.clear_cache()

    stale_row = _peer_row(name="stale remote")
    fresh_row = _peer_row(name="fresh remote")
    peer_rows._CACHE[str(tmp_path)] = peer_rows.ListingSnapshot(
        started=time.monotonic() - (peer_rows.LISTING_TTL_S + 30.0),
        rows=(stale_row,),
        unanswered=(),
        read_at_ms=int(time.time() * 1000),
    )

    refresh_entered = threading.Event()
    refresh_release = threading.Event()
    refresh_threads: list[str] = []

    def slow_read(root: Path | None, catalog: object | None) -> Any:
        refresh_threads.append(threading.current_thread().name)
        refresh_entered.set()
        assert refresh_release.wait(timeout=5.0)
        return (fresh_row,), (), frozenset({PEER})

    monkeypatch.setattr(peer_rows, "_read", slow_read)

    executors = ServerExecutors(interactive_workers=2, mesh_workers=2)
    pool = DesktopSessions(tmp_path, executors=executors)
    try:
        # Must return immediately with stale row while slow_read_listing is blocked!
        page1 = await asyncio.wait_for(pool.list(50, include_peers=True), timeout=2.0)
        assert [row["name"] for row in page1.remote] == ["stale remote"]
        # Second concurrent stale call must NOT stack a duplicate refresh.
        page2 = await asyncio.wait_for(pool.list(50, include_peers=True), timeout=2.0)
        assert [row["name"] for row in page2.remote] == ["stale remote"]

        assert await asyncio.to_thread(refresh_entered.wait, 5.0)
        assert len(refresh_threads) == 1
        assert refresh_threads[0].startswith("lop-io-mesh"), refresh_threads

        # Release the background refresh and confirm subsequent read gets fresh row.
        refresh_release.set()
        flight = pool._peer_refresher._flight
        if flight is not None:
            await asyncio.wait_for(flight[1], timeout=5.0)
        page3 = await pool.list(50, include_peers=True)
        assert [row["name"] for row in page3.remote] == ["fresh remote"]
        assert len(refresh_threads) == 1
    finally:
        refresh_release.set()
        await pool.close()
        executors.shutdown(wait=True)
        peer_rows.clear_cache()


@pytest.mark.asyncio
async def test_include_peers_cold_runs_mesh_concurrently_with_local_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cold ``include_peers=True`` runs ``mesh`` refresh in parallel with ``interactive`` scan."""
    from local_operator.server.utils import desktop_sessions as ds_mod
    from local_operator.server.utils.executors import ServerExecutors
    from local_operator.session import peer_rows

    (tmp_path / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _seed_session(tmp_path, MINE, name="local one")
    _join(monkeypatch)
    peer_rows.clear_cache()

    # A 2-party barrier can only pass if local scan (lop-io-fast) and peer read
    # (lop-io-mesh) execute genuinely concurrently on distinct executor pools.
    barrier = threading.Barrier(2, timeout=5.0)
    threads: dict[str, str] = {}
    real_cat = ds_mod.catalogue_page
    cold_row = _peer_row(name="cold remote")

    def barrier_cat(*args: Any, **kwargs: Any) -> Any:
        threads["local"] = threading.current_thread().name
        barrier.wait()
        return real_cat(*args, **kwargs)

    def barrier_read(root: Path | None, catalog: object | None) -> Any:
        threads["mesh"] = threading.current_thread().name
        barrier.wait()
        return (cold_row,), (), frozenset({PEER})

    monkeypatch.setattr(ds_mod, "catalogue_page", barrier_cat)
    monkeypatch.setattr(peer_rows, "_read", barrier_read)

    executors = ServerExecutors(interactive_workers=2, mesh_workers=2)
    pool = DesktopSessions(tmp_path, executors=executors)
    try:
        page = await asyncio.wait_for(pool.list(50, include_peers=True), timeout=5.0)
        assert [row["id"] for row in page.rows] == [MINE]
        assert [row["name"] for row in page.remote] == ["cold remote"]
        assert threads["local"].startswith("lop-io-fast"), threads
        assert threads["mesh"].startswith("lop-io-mesh"), threads
    finally:
        await pool.close()
        executors.shutdown(wait=True)
        peer_rows.clear_cache()


@pytest.mark.asyncio
async def test_boot_warmup_coordinator_warms_avatar_binding_and_peer_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 2 warms ``agent_avatar.agent_index`` on ``bg`` & kicks peer refresh on ``mesh``;
    first-request dispatch warm calls ``catalog.hydrate_binding_cache`` if present."""
    from local_operator import agent_avatar, bytecode
    from local_operator.compaction import tokens
    from local_operator.library import indexer as library_indexer_mod
    from local_operator.notifications import items as inbox_items
    from local_operator.server import app as app_module
    from local_operator.server.utils import first_request_warm
    from local_operator.server.utils.executors import ServerExecutors
    from local_operator.session import catalog as session_catalog
    from local_operator.session import index_prewarm, peer_rows

    (tmp_path / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _join(monkeypatch)
    peer_rows.clear_cache()

    called: dict[str, str] = {}
    peer_done = threading.Event()

    def fake_hydrate(root: Path) -> None:
        assert root == tmp_path
        called["hydrate"] = threading.current_thread().name

    def fake_avatar_index(root: Path) -> dict[str, Any]:
        assert root == tmp_path
        called["avatar"] = threading.current_thread().name
        return {}

    def fake_read_listing(root: Path | None = None, **kwargs: Any) -> Any:
        called["peer"] = threading.current_thread().name
        peer_done.set()
        return (), ()

    monkeypatch.setattr(session_catalog, "hydrate_binding_cache", fake_hydrate, raising=False)
    monkeypatch.setattr(agent_avatar, "agent_index", fake_avatar_index)
    monkeypatch.setattr(peer_rows, "read_listing", fake_read_listing)
    monkeypatch.setattr(app_module, "desktop_posture", lambda: SimpleNamespace(enabled=False))
    monkeypatch.setattr(first_request_warm, "warm_first_request_dispatch", lambda *a, **kw: None)
    monkeypatch.setattr(first_request_warm, "warm_cold_open_import", lambda *a, **kw: 0)
    monkeypatch.setattr(first_request_warm, "warm_cold_open_model_catalogue", lambda *a, **kw: 0)
    monkeypatch.setattr(inbox_items, "warm_shared_project_registry", lambda root: None)
    monkeypatch.setattr(tokens, "_ENCODING", object())
    monkeypatch.setattr(bytecode, "warm_bytecode_cache_in_background", lambda: None)
    monkeypatch.setattr(index_prewarm, "start_index_prewarm", lambda root: None)
    monkeypatch.setattr(library_indexer_mod, "is_running", lambda root: True)
    monkeypatch.setattr(library_indexer_mod, "ensure_started", lambda root: None)

    executors = ServerExecutors(interactive_workers=1, background_workers=2, mesh_workers=2)
    probe_app = FastAPI()
    pool = DesktopSessions(tmp_path, executors=executors)
    probe_app.state.desktop_sessions = pool
    cancelled = threading.Event()
    try:
        await asyncio.wait_for(
            app_module._boot_warmup_coordinator(
                probe_app,
                tmp_path,
                executors,
                stagger_all=True,
                cancelled=cancelled,
                owned_library_indexer=[None],
                wave1_delay_s=0.0,
                wave2_delay_s=0.0,
                paint_wait_cap_s=1.0,
            ),
            timeout=5.0,
        )
        assert await asyncio.to_thread(peer_done.wait, 5.0)
        assert called["hydrate"].startswith("lop-io-bg"), called
        assert called["avatar"].startswith("lop-io-bg"), called
        assert called["peer"].startswith("lop-io-mesh"), called
    finally:
        cancelled.set()
        await pool.close()
        executors.shutdown(wait=True)
        peer_rows.clear_cache()


@pytest.mark.asyncio
async def test_include_peers_seeded_row_survives_failed_refresh_without_main_thread_dial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seeded ``started=-inf`` row + failed ``mesh`` refresh must NEVER dial on MainThread."""
    from local_operator.server.utils.executors import ServerExecutors
    from local_operator.session import peer_rows

    (tmp_path / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _seed_session(tmp_path, MINE, name="local one")
    _join(monkeypatch)
    peer_rows.clear_cache()

    seeded = _peer_row(name="seeded remote")
    peer_rows.seed_peer_row(tmp_path, seeded)
    assert peer_rows.listing_age_s(tmp_path) == float("inf")

    dial_threads: list[str] = []

    def failing_read(root: Path | None, catalog: object | None) -> Any:
        dial_threads.append(threading.current_thread().name)
        raise RuntimeError("relay unavailable")

    monkeypatch.setattr(peer_rows, "_read", failing_read)

    executors = ServerExecutors(interactive_workers=2, mesh_workers=2)
    pool = DesktopSessions(tmp_path, executors=executors)
    try:
        page = await pool.list(50, include_peers=True)
        # Only the background mesh worker attempted the dial — zero MainThread dials.
        assert len(dial_threads) == 1
        assert dial_threads[0].startswith("lop-io-mesh"), dial_threads
        assert [row["id"] for row in page.rows] == [MINE]
        assert [row["name"] for row in page.remote] == ["seeded remote"]
    finally:
        await pool.close()
        executors.shutdown(wait=True)
        peer_rows.clear_cache()


@pytest.mark.asyncio
async def test_include_peers_concurrent_cache_clear_never_dials_on_main_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clearing ``peer_rows._CACHE`` between ``ensure_warm`` and projection never dials inline."""
    from local_operator.server.utils.executors import ServerExecutors
    from local_operator.session import peer_rows

    (tmp_path / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _seed_session(tmp_path, MINE, name="local one")
    _join(monkeypatch)
    peer_rows.clear_cache()

    peer_rows._CACHE[str(tmp_path)] = peer_rows.ListingSnapshot(
        started=time.monotonic(),
        rows=(_peer_row(name="cached remote"),),
        unanswered=(),
        read_at_ms=int(time.time() * 1000),
    )

    dial_threads: list[str] = []

    def spy_read(root: Path | None, catalog: object | None) -> Any:
        dial_threads.append(threading.current_thread().name)
        return (_peer_row(name="unexpected inline dial"),), (), frozenset({PEER})

    monkeypatch.setattr(peer_rows, "_read", spy_read)

    executors = ServerExecutors(interactive_workers=2, mesh_workers=2)
    pool = DesktopSessions(tmp_path, executors=executors)

    # Clear the cache right as ensure_warm() finishes, racing the projection call.
    real_ensure_warm = pool._peer_refresher.ensure_warm

    async def clearing_ensure_warm() -> None:
        await real_ensure_warm()
        peer_rows.clear_cache()

    monkeypatch.setattr(pool._peer_refresher, "ensure_warm", clearing_ensure_warm)

    try:
        page = await pool.list(50, include_peers=True)
        assert dial_threads == [], f"MainThread dialed relay after cache clear: {dial_threads}"
        assert page.remote == []
    finally:
        await pool.close()
        executors.shutdown(wait=True)
        peer_rows.clear_cache()


@pytest.mark.asyncio
async def test_peer_refresher_kick_skips_redundant_refresh_when_fresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``kick()`` skips dialling when ``peer_rows`` already holds a fresh snapshot."""
    from local_operator.server.utils.executors import ServerExecutors
    from local_operator.session import peer_rows

    peer_rows.clear_cache()
    peer_rows._CACHE[str(tmp_path)] = peer_rows.ListingSnapshot(
        started=time.monotonic(),
        rows=(_peer_row(name="already fresh"),),
        unanswered=(),
        read_at_ms=int(time.time() * 1000),
    )

    dials: list[str] = []

    def spy_read(root: Path | None, catalog: object | None) -> Any:
        dials.append(threading.current_thread().name)
        return (_peer_row(name="refreshed"),), (), frozenset({PEER})

    monkeypatch.setattr(peer_rows, "_read", spy_read)

    executors = ServerExecutors(interactive_workers=1, mesh_workers=2)
    pool = DesktopSessions(tmp_path, executors=executors)
    try:
        # Fresh cache -> kick() is a no-op (returns None, zero dials).
        assert pool._peer_refresher.kick() is None
        assert dials == []

        # force=True still runs a mesh refresh even when fresh.
        forced = pool._peer_refresher.kick(force=True)
        assert forced is not None
        await asyncio.wait_for(forced, timeout=5.0)
        assert len(dials) == 1
        assert dials[0].startswith("lop-io-mesh"), dials
    finally:
        await pool.close()
        executors.shutdown(wait=True)
        peer_rows.clear_cache()


def test_peer_catalogue_reuses_stale_cached_listing_without_redundant_fanout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``peer_catalogue`` reuses a finite cached listing (fresh or stale) instead of
    triggering a second blocking ``net_catalog`` relay fan-out."""
    from local_operator.server.utils import desktop_mesh as dm_utils
    from local_operator.session import peer_rows

    (tmp_path / "network" / "networks").mkdir(parents=True, exist_ok=True)
    _join(
        monkeypatch,
        FakeRelay(
            {
                "net_peer_ls": [
                    {
                        "device_id": PEER,
                        "name": "build-box",
                        "network_id": NET_ONE,
                        "reachable": True,
                        "reason": "",
                        "last_seen_at": 1789400123.4,
                    }
                ]
            }
        ),
    )
    peer_rows.clear_cache()
    peer_rows._CACHE[str(tmp_path)] = peer_rows.ListingSnapshot(
        started=time.monotonic() - (peer_rows.LISTING_TTL_S + 60.0),
        rows=(_peer_row(id="c" * 12), _peer_row(id="d" * 12)),
        unanswered=(),
        read_at_ms=int(time.time() * 1000),
    )

    fanout_calls = 0

    def spy_read(*args: Any, **kwargs: Any) -> Any:
        nonlocal fanout_calls
        fanout_calls += 1
        return (), (), None

    monkeypatch.setattr(peer_rows, "_read", spy_read)
    try:
        result = dm_utils.peer_catalogue(tmp_path)
        assert fanout_calls == 0, "stale cached listing must not trigger redundant net_catalog dial"
        assert result["peers"][0]["session_count"] == 2
    finally:
        peer_rows.clear_cache()
