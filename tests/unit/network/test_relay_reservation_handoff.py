"""Relay reservation handoff on in-memory ownership states, without transport."""

from __future__ import annotations

import socket
import threading
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from local_operator.network import invite, relay
from local_operator.network.handshake import Handshake

_ADDR = ("synthetic-source", 0)
# A sentinel without any socket methods: neither state boundary can touch a carrier.
_NO_SOCKET = cast(socket.socket, object())


class _EndInMemoryCheck(Exception):
    """Leave the ceremony before any protocol, copying no wire/refusal behavior."""


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> relay.RelayServer:
    """Initialize just the real accounting primitives, without identity or I/O."""
    server = relay.RelayServer.__new__(relay.RelayServer)
    server.root = Path("unused")
    server._preauth = relay.PreauthLimiter(per_source=2, burst=2, rate_per_s=0)
    server._inbound_source_slot = threading.local()
    server._handshake_slots = threading.BoundedSemaphore(1)
    server._handshakes_lock = threading.Lock()
    server._handshakes_active = 0
    server._pair_parked_lock = threading.Lock()
    server._pair_parked = 0
    monkeypatch.setattr(server, "sync_self_endpoints", lambda: None)
    record = SimpleNamespace(invite=lambda _: SimpleNamespace(expires_at=0))
    monkeypatch.setattr(relay.store, "load", lambda *_: record)
    monkeypatch.setattr(relay, "set_pair_keepalive", lambda _: None)
    monkeypatch.setattr(server, "_clear_ceremony", lambda *_: None)
    return server


def _check_pair(server: relay.RelayServer, redeemed_source_slot: ExitStack | None = None) -> None:
    handshake = cast(Handshake, SimpleNamespace(join_block={}, codec=object))
    result = SimpleNamespace(network_id="synthetic-network", peer_device_id="synthetic-device")
    server._run_pair_listener(
        _NO_SOCKET, handshake, result, "synthetic", redeemed_source_slot=redeemed_source_slot
    )


def test_ceremony_slot_returns_even_when_record_cleanup_fails(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cleanup failure propagates without leaking or freeing an unrelated slot."""
    assert server._take_pair_slot(), "an unrelated ceremony already owns a slot"

    def end_check(*_: object) -> None:
        assert server._pair_parked == 2
        raise _EndInMemoryCheck

    def fail_cleanup(*_: object) -> None:
        assert server._pair_parked == 2, "the slot still covers record cleanup"
        raise OSError("synthetic record cleanup failure")

    monkeypatch.setattr(invite, "check_offer_policy", end_check)
    monkeypatch.setattr(server, "_clear_ceremony", fail_cleanup)
    with pytest.raises(OSError, match="synthetic record cleanup failure"):
        _check_pair(server)
    assert server._pair_parked == 1, "only the unrelated ceremony still owns a slot"


@pytest.mark.parametrize(
    ("state", "fail_cleanup"),
    [
        pytest.param("verified", False, id="verified"),
        pytest.param("unverified", False, id="unverified"),
        pytest.param("slot_refused", False, id="slot-refused"),
        pytest.param("verified", True, id="verified-cleanup-failure"),
    ],
)
def test_only_verified_redemption_with_a_ceremony_slot_reclassifies_source(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch, state: str, fail_cleanup: bool
) -> None:
    """Run the worker and ceremony lifetimes from synthetic ownership states."""
    source = relay.preauth_source_key(_ADDR)
    assert server._preauth.admit(source) == "", "this worker owns one source unit"
    assert server._preauth.admit(source) == "", "unrelated work owns another unit"
    assert server._handshake_slots.acquire(blocking=False)
    server._handshakes_active += 1
    if state == "slot_refused":
        for _ in range(relay.PAIR_PARKED_CEREMONY_CAP):
            assert server._take_pair_slot()
    original_parked = server._pair_parked
    take_slot = server._take_pair_slot

    def check_slot_acquire() -> bool:
        assert server._preauth.inflight(source) == 2, "source still held when acquiring"
        return take_slot()

    monkeypatch.setattr(server, "_take_pair_slot", check_slot_acquire)

    def end_check(*_: object) -> None:
        expected_units = 1 if state == "verified" else 2
        assert server._preauth.inflight(source) == expected_units
        if state == "verified":
            assert server._preauth.admit(source) == "handshake_source_rate"
        assert server._pair_parked == original_parked + (state != "slot_refused")
        assert not server._handshake_slots.acquire(blocking=False)
        assert server.reload_blocker() == "1 relay handshake(s) in flight"
        raise _EndInMemoryCheck(state)

    if state == "slot_refused":
        monkeypatch.setattr(relay.store, "mutate", end_check)
    else:
        monkeypatch.setattr(invite, "check_offer_policy", end_check)

    if fail_cleanup:

        def clear(*_: object) -> None:
            assert server._pair_parked == original_parked + 1
            assert server.reload_blocker() == "1 relay handshake(s) in flight"
            raise OSError("synthetic record cleanup failure")

        monkeypatch.setattr(server, "_clear_ceremony", clear)

    def run_to_ceremony(*_: object) -> None:
        redeemed = None if state == "unverified" else server._inbound_source_slot.held
        try:
            _check_pair(server, redeemed)
        finally:
            assert server._preauth.inflight(source) == (1 if state == "verified" else 2)
            assert server._pair_parked == original_parked
            assert server.reload_blocker() is not None, "worker has not exited yet"

    monkeypatch.setattr(server, "_run_inbound_handshake", run_to_ceremony)
    error, message = (
        (OSError, "synthetic record cleanup failure")
        if fail_cleanup
        else (_EndInMemoryCheck, state)
    )
    with pytest.raises(error, match=message):
        server._handshake_inbound(_NO_SOCKET, _ADDR)
    assert server._preauth.inflight(source) == 1, "worker exit must not free someone else's unit"
    assert server._handshake_slots.acquire(blocking=False)
    assert server.reload_blocker() is None
