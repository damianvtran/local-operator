"""NAT64 dial fallback (``network.nat64``), driven by a fake resolver and route check.

No test here touches a real network: the resolver, the IPv4 route check, the
network identity and the connector are all injected, so each case states
exactly what the OS "said" and asserts what was dialled. The RFC 6052 vectors
are the RFC's own §2.4 table (192.0.2.33 under 2001:db8::/32../96).
"""

from __future__ import annotations

import errno
import ipaddress
import logging
import socket
import threading
import time
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.network import nat64, relay

V4 = "192.0.2.33"
PUBLIC_V4 = "203.0.113.7"  # TEST-NET-3: ``is_global`` is False, so WKP tests use a real-shaped one
GLOBAL_V4 = "8.8.4.4"
PORT = 4097


class FakeResolver:
    """``getaddrinfo`` stand-in: answers by ``(host, family)``, records every call."""

    def __init__(
        self, answers: dict[tuple[str, int], list[str]] | None = None, raises: bool = False
    ):
        self.answers = answers or {}
        self.raises = raises
        self.calls: list[tuple[str, int]] = []

    def __call__(self, host: str, port: Any, family: int = 0, type: int = 0, *a: Any) -> list[Any]:
        self.calls.append((host, family))
        if self.raises:
            raise socket.gaierror(socket.EAI_NONAME, "boom")
        out = []
        for (name, fam), addresses in self.answers.items():
            if name != host or (family not in (0, socket.AF_UNSPEC) and fam != family):
                continue
            for address in addresses:
                sockaddr = (address, port, 0, 0) if fam == socket.AF_INET6 else (address, port)
                out.append((fam, socket.SOCK_STREAM, 6, "", sockaddr))
        return out


class FakeConnector:
    """Fails every IPv4 dial with ``ENETUNREACH`` (an IPv6-only host); IPv6 succeeds."""

    def __init__(self, v4_error: OSError | None = None, v6_ok: bool = True):
        self.v4_error = v4_error or OSError(errno.ENETUNREACH, "Network is unreachable")
        self.v6_ok = v6_ok
        self.dialled: list[str] = []

    def __call__(self, address: tuple[str, int], timeout: float | None = None) -> Any:
        host = address[0]
        self.dialled.append(host)
        if ":" in host:
            if self.v6_ok:
                return f"sock:{host}"
            raise OSError(errno.ECONNREFUSED, "refused")
        raise self.v4_error


@pytest.fixture(autouse=True)
def _fresh_hints() -> None:
    nat64.HINTS.clear()


def dial(
    host: str,
    resolver: FakeResolver,
    connector: FakeConnector,
    *,
    route: bool | None = False,
    key: str | None = "2001:db8:aaaa::/64",
) -> Any:
    return nat64.create_connection(
        (host, PORT),
        timeout=5.0,
        resolver=resolver,
        route_check=lambda _address: route,
        key_reader=lambda: key,
        connector=connector,
    )


def test_os_synthesis_is_dialled_first() -> None:
    synthesised = "64:ff9b::808:404"  # what macOS returns for the literal on NAT64
    resolver = FakeResolver({(GLOBAL_V4, socket.AF_INET6): [synthesised]})
    connector = FakeConnector()
    assert dial(GLOBAL_V4, resolver, connector) == f"sock:{synthesised}"
    assert connector.dialled == [GLOBAL_V4, synthesised]
    # The OS answered; discovery was never needed.
    assert ("ipv4only.arpa", socket.AF_INET6) not in resolver.calls


def test_os_answer_that_does_not_embed_the_target_is_ignored() -> None:
    # A resolver answering the literal with an arbitrary AAAA is not a synthesis.
    resolver = FakeResolver({(V4, socket.AF_INET6): ["2001:db8::dead"]})
    connector = FakeConnector()
    with pytest.raises(OSError) as raised:
        dial(V4, resolver, connector)
    assert raised.value.errno == errno.ENETUNREACH
    assert connector.dialled == [V4]


def test_discovery_well_known_prefix(caplog: pytest.LogCaptureFixture) -> None:
    resolver = FakeResolver(
        {("ipv4only.arpa", socket.AF_INET6): ["64:ff9b::c000:aa", "64:ff9b::c000:ab"]}
    )
    connector = FakeConnector()
    with caplog.at_level(logging.INFO, logger=nat64.__name__):
        assert dial(GLOBAL_V4, resolver, connector) == "sock:64:ff9b::808:404"
    assert connector.dialled == [GLOBAL_V4, "64:ff9b::808:404"]
    lines = [r.getMessage() for r in caplog.records if r.name == nat64.__name__]
    assert lines == ["nat64 dial synthesis used (prefix source: ipv4only.arpa)"]
    # Log carries the prefix SOURCE only, never the peer's address.
    assert GLOBAL_V4 not in lines[0] and "808:404" not in lines[0]


@pytest.mark.parametrize(
    ("discovered", "length", "expected"),
    [
        # RFC 6052 §2.4 table, with 192.0.0.170 discovered and 192.0.2.33 embedded.
        ("2001:db8:122:344::c000:aa", 96, "2001:db8:122:344::c000:221"),
        ("2001:db8:122:344:c0:0:aa00:0", 64, "2001:db8:122:344:c0:2:2100:0"),
        ("2001:db8:122:3c0:0:aa::", 56, "2001:db8:122:3c0:0:221::"),
        ("2001:db8:122:c000:0:aa00::", 48, "2001:db8:122:c000:2:2100::"),
        ("2001:db8:1c0:0:aa::", 40, "2001:db8:1c0:2:21::"),
        ("2001:db8:c000:aa::", 32, "2001:db8:c000:221::"),
    ],
)
def test_network_specific_prefix_lengths(discovered: str, length: int, expected: str) -> None:
    pref = nat64.prefix_from_discovery([ipaddress.IPv6Address(discovered)])
    assert pref is not None and pref.length == length
    resolver = FakeResolver({("ipv4only.arpa", socket.AF_INET6): [discovered]})
    connector = FakeConnector()
    # A network-specific prefix MAY carry a non-global IPv4 (RFC 6052 §3.1).
    assert dial(V4, resolver, connector) == f"sock:{ipaddress.IPv6Address(expected)}"


def test_well_known_prefix_refuses_non_global_ipv4() -> None:
    resolver = FakeResolver({("ipv4only.arpa", socket.AF_INET6): ["64:ff9b::c000:aa"]})
    connector = FakeConnector()
    with pytest.raises(OSError):
        dial("10.0.0.5", resolver, connector)
    assert connector.dialled == ["10.0.0.5"]


def test_hint_reused_on_same_network_and_dropped_on_change() -> None:
    resolver = FakeResolver({("ipv4only.arpa", socket.AF_INET6): ["2001:db8:64::c000:aa"]})
    dial(GLOBAL_V4, resolver, FakeConnector(), key="net-A")
    assert resolver.calls.count(("ipv4only.arpa", socket.AF_INET6)) == 1

    # Same network: the hint answers, no second discovery.
    connector = FakeConnector()
    with_hint = dial(PUBLIC_V4, resolver, connector, key="net-A")
    assert with_hint == "sock:2001:db8:64::cb00:7107"
    assert resolver.calls.count(("ipv4only.arpa", socket.AF_INET6)) == 1

    # A different network: the old prefix is NOT used; this network has none.
    resolver.answers = {}
    connector = FakeConnector()
    with pytest.raises(OSError):
        dial(PUBLIC_V4, resolver, connector, key="net-B")
    assert connector.dialled == [PUBLIC_V4]
    assert nat64.HINTS.get("net-A") is None  # dropped, not parked for later


def test_unidentifiable_network_never_caches() -> None:
    resolver = FakeResolver({("ipv4only.arpa", socket.AF_INET6): ["64:ff9b::c000:aa"]})
    dial(GLOBAL_V4, resolver, FakeConnector(), key=None)
    dial(GLOBAL_V4, resolver, FakeConnector(), key=None)
    assert resolver.calls.count(("ipv4only.arpa", socket.AF_INET6)) == 2


@pytest.mark.parametrize(
    "discovered",
    [
        "fe80::c000:aa",  # link-local
        "ff02::c000:aa",  # multicast
        "::c000:aa",  # all-zero prefix (IPv4-compatible)
        "::ffff:192.0.0.170",  # IPv4-mapped: rides the missing IPv4 stack
        "::1:c000:aa",  # under ::/96 too
        "fec0::c000:aa",  # site-local
    ],
)
def test_invalid_prefix_rejected(discovered: str) -> None:
    resolver = FakeResolver({("ipv4only.arpa", socket.AF_INET6): [discovered]})
    connector = FakeConnector()
    with pytest.raises(OSError) as raised:
        dial(GLOBAL_V4, resolver, connector)
    assert raised.value.errno == errno.ENETUNREACH
    assert connector.dialled == [GLOBAL_V4]
    assert nat64.HINTS.get("2001:db8:aaaa::/64") is None


def test_nonzero_u_octet_is_not_a_prefix() -> None:
    # /64 layout with 192.0.0.170 in place but bits 64-71 set.
    weird = ipaddress.IPv6Address("2001:db8:122:344:ffc0:0:aa00:0")
    assert nat64.prefix_from_discovery([weird]) is None


def test_ipv4_route_present_means_zero_resolver_calls() -> None:
    resolver = FakeResolver({(V4, socket.AF_INET6): ["64:ff9b::c000:221"]})
    connector = FakeConnector(v4_error=OSError(errno.ECONNREFUSED, "refused"))
    with pytest.raises(OSError) as raised:
        dial(V4, resolver, connector, route=True)
    assert raised.value.errno == errno.ECONNREFUSED
    assert resolver.calls == []
    assert connector.dialled == [V4]


def test_unknown_route_with_a_non_route_error_does_nothing() -> None:
    resolver = FakeResolver()
    connector = FakeConnector(v4_error=TimeoutError("timed out"))
    with pytest.raises(TimeoutError):
        dial(V4, resolver, connector, route=None)
    assert resolver.calls == []


def test_successful_first_dial_never_consults_anything() -> None:
    resolver = FakeResolver()
    checks: list[str] = []
    sock = nat64.create_connection(
        (V4, PORT),
        timeout=1.0,
        resolver=resolver,
        route_check=lambda a: checks.append(a) or False,
        key_reader=lambda: "k",
        connector=cast(Any, lambda address, timeout=None: "sock:v4"),
    )
    assert sock == "sock:v4" and resolver.calls == [] and checks == []


@pytest.mark.parametrize("host", ["2001:db8::5", "::1"])
def test_ipv6_target_unchanged(host: str) -> None:
    resolver = FakeResolver()
    connector = FakeConnector(v6_ok=False)
    with pytest.raises(OSError) as raised:
        dial(host, resolver, connector)
    assert raised.value.errno == errno.ECONNREFUSED
    assert connector.dialled == [host] and resolver.calls == []


def test_hostname_with_aaaa_unchanged() -> None:
    resolver = FakeResolver(
        {
            ("peer.example", socket.AF_INET): [GLOBAL_V4],
            ("peer.example", socket.AF_INET6): ["2001:db8::9"],
        }
    )
    connector = FakeConnector()
    with pytest.raises(OSError):
        dial("peer.example", resolver, connector)
    assert connector.dialled == ["peer.example"]
    assert resolver.calls == [("peer.example", socket.AF_UNSPEC)]


def test_hostname_resolving_only_to_ipv4_is_synthesised() -> None:
    resolver = FakeResolver(
        {
            ("peer.example", socket.AF_INET): [GLOBAL_V4],
            (GLOBAL_V4, socket.AF_INET6): ["64:ff9b::808:404"],
        }
    )
    connector = FakeConnector()
    assert dial("peer.example", resolver, connector) == "sock:64:ff9b::808:404"


class RaisesForLiteral(FakeResolver):
    """glibc: an IPv4 literal asked for AF_INET6 is EAI_ADDRFAMILY, never a synthesis."""

    def __call__(self, host: str, port: Any, family: int = 0, *a: Any) -> list[Any]:
        if family == socket.AF_INET6 and host[:1].isdigit():
            self.calls.append((host, family))
            raise socket.gaierror(socket.EAI_ADDRFAMILY, "Address family not supported")
        return super().__call__(host, port, family, *a)


def test_os_literal_lookup_raising_still_tries_discovery() -> None:
    # Found on the real-path rig (Linux netns, IPv6-only): the OS step raising
    # must fall through to ipv4only.arpa, not abort the fallback.
    resolver = RaisesForLiteral({("ipv4only.arpa", socket.AF_INET6): ["64:ff9b::c000:aa"]})
    assert dial(GLOBAL_V4, resolver, FakeConnector()) == "sock:64:ff9b::808:404"


def test_resolver_raising_surfaces_original_error() -> None:
    original = OSError(errno.ENETUNREACH, "Network is unreachable")
    connector = FakeConnector(v4_error=original)
    with pytest.raises(OSError) as raised:
        dial(V4, FakeResolver(raises=True), connector)
    assert raised.value is original


def test_synthesised_dial_failing_surfaces_original_error() -> None:
    original = OSError(errno.ENETUNREACH, "Network is unreachable")
    resolver = FakeResolver({(GLOBAL_V4, socket.AF_INET6): ["64:ff9b::808:404"]})
    connector = FakeConnector(v4_error=original, v6_ok=False)
    with pytest.raises(OSError) as raised:
        dial(GLOBAL_V4, resolver, connector)
    assert raised.value is original
    assert connector.dialled == [GLOBAL_V4, "64:ff9b::808:404"]  # it really tried


class _DialWriteSpy:
    """Every file opened for writing BY THE DIAL made inside this ``with`` block.

    WHOSE WRITES COUNT. The seams this patches (``builtins.open``, ``os.open``,
    ``Path.write_text``/``write_bytes``) are process-wide, but the property under
    test is about one call: "``create_connection`` persists nothing". So a write
    is recorded only when it is made by a thread the dial runs on:

    * the thread that entered the block (the dial's caller), and
    * every thread started FROM such a thread while the block is open,
      transitively. That second half is not optional: a dial with a timeout does
      not stay on its caller's thread -- ``nat64._resolve`` runs each resolver
      call on a ``nat64-getaddrinfo`` ``threading.Thread`` and joins it -- so a
      spy that only watched the caller would be blind to the lookup half of the
      very code it claims to cover. ``followed`` is exposed so a test can assert
      the worker really was watched rather than assume it.

    Everything else in the process is somebody else's write. An xdist worker
    keeps the daemon threads earlier tests left running; one of them opening a
    file during these few milliseconds used to fail this test with paths the dial
    never touched (a merge-gate shard recorded ``/tmp/lop-runtime-*.log`` and
    ``/dev/null``: a runtime spawn's capture file and its stdin, from another
    test's still-running engage loop).

    RECORD AND FORWARD, NEVER SWALLOW. Each spy calls the real function for
    every thread, recorded or not. The previous ``Path.write_*`` stand-ins
    returned without writing, which silently dropped any write another thread
    made while the test ran -- a test must not corrupt its neighbours' state to
    observe its own.

    Threads are tracked as ``Thread`` objects, not idents: an ident is reused as
    soon as its thread ends, so a set of idents could adopt an unrelated thread
    that happened to inherit a finished lookup worker's number.
    """

    def __init__(self) -> None:
        self.writes: list[Any] = []
        self.followed: set[threading.Thread] = set()
        self._patch = pytest.MonkeyPatch()

    def _mine(self) -> bool:
        return threading.current_thread() in self.followed

    def __enter__(self) -> "_DialWriteSpy":
        import builtins
        import os

        real_open = builtins.open
        real_os_open = os.open
        real_write_text = Path.write_text
        real_write_bytes = Path.write_bytes
        real_start = threading.Thread.start
        self.followed.add(threading.current_thread())

        def spy_open(file: Any, mode: str = "r", *a: Any, **k: Any) -> Any:
            if self._mine() and any(flag in mode for flag in "wax+"):
                self.writes.append(file)
            return real_open(file, mode, *a, **k)

        def spy_os_open(path: Any, flags: int, *a: Any, **k: Any) -> Any:
            if self._mine() and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                self.writes.append(path)
            return real_os_open(path, flags, *a, **k)

        def spy_write_text(path: Path, *a: Any, **k: Any) -> Any:
            if self._mine():
                self.writes.append(path)
            return real_write_text(path, *a, **k)

        def spy_write_bytes(path: Path, *a: Any, **k: Any) -> Any:
            if self._mine():
                self.writes.append(path)
            return real_write_bytes(path, *a, **k)

        def spy_start(thread: threading.Thread, *a: Any, **k: Any) -> Any:
            # Adopted BEFORE the real start, so the child is already followed by
            # the time its first statement can run.
            if self._mine():
                self.followed.add(thread)
            return real_start(thread, *a, **k)

        self._patch.setattr(builtins, "open", spy_open)
        self._patch.setattr(os, "open", spy_os_open)
        self._patch.setattr(Path, "write_text", spy_write_text)
        self._patch.setattr(Path, "write_bytes", spy_write_bytes)
        self._patch.setattr(threading.Thread, "start", spy_start)
        return self

    def __exit__(self, *_exc: Any) -> None:
        # Undone at block exit, not at test teardown: the process-wide seams are
        # replaced for exactly as long as the dials take.
        self._patch.undo()

    @property
    def workers(self) -> list[str]:
        """Names of the threads the dial started (its caller excluded)."""
        return sorted(t.name for t in self.followed if t is not threading.current_thread())


def test_hint_is_never_written_to_disk() -> None:
    resolver = FakeResolver({("ipv4only.arpa", socket.AF_INET6): ["64:ff9b::c000:aa"]})
    with _DialWriteSpy() as spy:
        dial(GLOBAL_V4, resolver, FakeConnector())
        dial(GLOBAL_V4, resolver, FakeConnector())  # hint path
    writes = spy.writes
    assert writes == []
    # The spy's reach is checked, not assumed: these dials carry a timeout, so
    # their lookups ran on worker threads, and an empty list means nothing only
    # if those threads were being watched. Should the dial ever hand its lookups
    # to something this spy cannot follow (an executor's pre-existing thread),
    # this fails and the spy has to learn the new route.
    assert spy.workers and set(spy.workers) == {"nat64-getaddrinfo"}, spy.workers


def test_the_write_spy_ignores_a_thread_the_dial_did_not_start(tmp_path: Path) -> None:
    """The merge-gate failure, forced: a foreign thread writes DURING both dials.

    The foreign thread is started before the spy opens -- the shape of a daemon
    thread an earlier test left alive in this xdist worker -- and the connector
    (which runs inside the dial) releases it and waits for it, so its writes are
    not merely concurrent with the dials but provably inside them. They must not
    be attributed to the dial, and they must still reach the disk.
    """
    import os

    rounds = [(threading.Event(), threading.Event()) for _ in range(2)]
    text, plain, raw = tmp_path / "text", tmp_path / "plain", tmp_path / "raw"

    def foreign() -> None:
        for go, done in rounds:
            assert go.wait(30)
            text.write_text(text.read_text() + "t" if text.exists() else "t")
            plain.write_bytes(b"b")
            with open(plain, "a") as handle:
                handle.write("a")
            os.close(os.open(raw, os.O_WRONLY | os.O_CREAT))
            done.set()

    class ReleasesTheForeignWriter(FakeConnector):
        def __init__(self, go: threading.Event, done: threading.Event) -> None:
            super().__init__()
            self.go, self.done = go, done

        def __call__(self, address: tuple[str, int], timeout: float | None = None) -> Any:
            self.go.set()
            assert self.done.wait(30), "the foreign writer never ran inside the dial"
            return super().__call__(address, timeout)

    helper = threading.Thread(target=foreign, name="left-by-an-earlier-test", daemon=True)
    helper.start()
    resolver = FakeResolver({("ipv4only.arpa", socket.AF_INET6): ["64:ff9b::c000:aa"]})
    with _DialWriteSpy() as spy:
        dial(GLOBAL_V4, resolver, ReleasesTheForeignWriter(*rounds[0]))
        dial(GLOBAL_V4, resolver, ReleasesTheForeignWriter(*rounds[1]))  # hint path
    helper.join(30)
    assert not helper.is_alive()
    assert spy.writes == []
    # Forwarded, not swallowed: every foreign write is on disk, both rounds.
    assert text.read_text() == "tt"
    assert plain.read_bytes() == b"ba"
    assert raw.exists()


def test_the_write_spy_catches_a_write_on_the_calling_thread(tmp_path: Path) -> None:
    """The control: a dial that DOES write, on its caller's thread, is caught."""
    import os

    target = tmp_path / "hint.json"

    class Persists(FakeConnector):
        def __call__(self, address: tuple[str, int], timeout: float | None = None) -> Any:
            if ":" in address[0]:  # the synthesised dial, i.e. inside the fallback
                target.write_text("{}")
                target.write_bytes(b"{}")
                with open(target, "w") as handle:
                    handle.write("{}")
                os.close(os.open(target, os.O_WRONLY))
            return super().__call__(address, timeout)

    resolver = FakeResolver({("ipv4only.arpa", socket.AF_INET6): ["64:ff9b::c000:aa"]})
    with _DialWriteSpy() as spy:
        dial(GLOBAL_V4, resolver, Persists())
    # Four writes, each recorded at least once and nothing else recorded. ">="
    # because whether ``Path.write_*`` reaches the file through the patched
    # ``builtins.open`` attribute as well is pathlib's business and has moved
    # between interpreter versions; a double record is still a caught write.
    assert len(spy.writes) >= 4 and set(spy.writes) == {target}, spy.writes
    assert target.read_text() == "{}"  # recorded AND forwarded


def test_the_write_spy_follows_the_dials_lookup_thread(tmp_path: Path) -> None:
    """A write made on the ``nat64-getaddrinfo`` worker is the dial's write too."""
    target = tmp_path / "prefix-cache"
    seen: list[str] = []

    class PersistsFromTheLookup(FakeResolver):
        def __call__(self, host: str, port: Any, family: int = 0, *a: Any) -> list[Any]:
            seen.append(threading.current_thread().name)
            with open(target, "a") as handle:
                handle.write(host)
            return super().__call__(host, port, family, *a)

    resolver = PersistsFromTheLookup({("ipv4only.arpa", socket.AF_INET6): ["64:ff9b::c000:aa"]})
    caller = threading.current_thread().name
    with _DialWriteSpy() as spy:
        dial(GLOBAL_V4, resolver, FakeConnector())
    # The premise, pinned: the resolver did NOT run on the caller's thread, so a
    # caller-only spy would have reported an empty list here.
    assert seen and caller not in seen and set(seen) == {"nat64-getaddrinfo"}
    assert spy.writes == [target] * len(seen)


def test_route_check_sends_nothing_and_reads_kernel_table() -> None:
    # Real syscall, no packet: TEST-NET-1 either has a route (True) or not (False/None),
    # but the call must not raise or block.
    assert nat64.ipv4_route("192.0.2.1") in (True, False, None)


def test_relay_dial_sites_use_the_seam(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both mesh dial sites go through ``nat64.create_connection`` (one seam, not copies)."""
    seen: list[tuple[str, int]] = []

    def fake(address: tuple[str, int], timeout: float | None = None, **_: Any) -> Any:
        seen.append(address)
        raise OSError(errno.ENETUNREACH, "no route")

    monkeypatch.setattr(nat64, "create_connection", fake)
    # A NAME: since #4260 an IP literal is dialled on a hand-built socket and
    # reaches NAT64 through ``nat64.fallback`` instead (pinned further down).
    probe = relay.probe_candidates(["relay.invalid:4097"], deadline=None, connect_cap=1.0)
    assert ("relay.invalid", 4097) in seen
    assert probe.sock is None and probe.winner == ""
    # ``RelayServer.dial`` needs a whole relay to drive; its source is the cheap,
    # exact proof that its own connect (the non-probe path) is the same seam.
    import inspect

    source = inspect.getsource(relay.RelayServer.dial)
    assert "nat64.create_connection(" in source
    assert "socket.create_connection(" not in source


# --- round 1 remediation (60334 S1-S3, review M1/N2) -----------------------------


class SlowResolver(FakeResolver):
    """A resolver stuck for ``delay`` seconds per call: broken DNS on a v6-only network."""

    def __init__(self, delay: float, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.delay = delay
        # Lets a test end an abandoned lookup early, so no thread outlives it.
        self.release = threading.Event()

    def __call__(self, host: str, port: Any, family: int = 0, type: int = 0, *a: Any) -> list[Any]:
        self.release.wait(self.delay)
        return super().__call__(host, port, family, type, *a)


class TimedConnector(FakeConnector):
    """Records the timeout each dial was given."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.timeouts: list[float | None] = []

    def __call__(self, address: tuple[str, int], timeout: float | None = None) -> Any:
        self.timeouts.append(timeout)
        return super().__call__(address, timeout)


def test_slow_resolver_cannot_stretch_the_dial_past_its_budget() -> None:
    # S1: 1.0 s budget, a 2.0 s resolver. The dial must end at the budget with
    # the ORIGINAL error, not after the lookup plus a fresh retry timeout.
    original = OSError(errno.ENETUNREACH, "Network is unreachable")
    resolver = SlowResolver(2.0, {("ipv4only.arpa", socket.AF_INET6): ["64:ff9b::c000:aa"]})
    connector = TimedConnector(v4_error=original)
    started = time.monotonic()
    with pytest.raises(OSError) as raised:
        nat64.create_connection(
            (GLOBAL_V4, PORT),
            timeout=1.0,
            resolver=resolver,
            route_check=lambda _a: False,
            key_reader=lambda: "k",
            connector=connector,
        )
    elapsed = time.monotonic() - started
    assert raised.value is original
    assert elapsed < 1.5, elapsed
    assert connector.dialled == [GLOBAL_V4]  # no synthesised dial after expiry
    # The abandoned lookup is still running (getaddrinfo cannot be cancelled);
    # end it here so it does not outlive the test.
    resolver.release.set()
    for thread in threading.enumerate():
        if thread.name == "nat64-getaddrinfo":
            thread.join(2.0)


def test_synthesised_connect_gets_only_the_time_left() -> None:
    # S1: lookups spend part of the budget; the retry connect gets the rest,
    # not the whole budget again.
    resolver = SlowResolver(0.3, {("ipv4only.arpa", socket.AF_INET6): ["64:ff9b::c000:aa"]})
    connector = TimedConnector()
    sock = nat64.create_connection(
        (GLOBAL_V4, PORT),
        timeout=2.0,
        resolver=resolver,
        route_check=lambda _a: False,
        key_reader=lambda: "k",
        connector=connector,
    )
    assert sock == "sock:64:ff9b::808:404"
    retry_timeout = connector.timeouts[1]
    # Two lookups (OS literal, ipv4only.arpa) at 0.3 s each have been spent.
    assert retry_timeout is not None and retry_timeout <= 2.0 - 0.6 + 0.05, retry_timeout


def test_os_answer_under_well_known_prefix_for_non_global_ipv4_is_refused() -> None:
    # S2/N1: the OS is held to RFC 6052 §3.1 like discovery and the hint.
    resolver = FakeResolver({("10.0.0.5", socket.AF_INET6): ["64:ff9b::a00:5"]})
    connector = FakeConnector()
    with pytest.raises(OSError) as raised:
        dial("10.0.0.5", resolver, connector)
    assert raised.value.errno == errno.ENETUNREACH
    assert connector.dialled == ["10.0.0.5"]


def test_os_answer_under_network_specific_prefix_for_non_global_ipv4_is_used() -> None:
    # The restriction is the WELL-KNOWN prefix's only; an operator's own prefix may.
    resolver = FakeResolver({("10.0.0.5", socket.AF_INET6): ["2001:db8:64::a00:5"]})
    assert dial("10.0.0.5", resolver, FakeConnector()) == "sock:2001:db8:64::a00:5"


def test_os_answer_with_invalid_prefix_is_refused() -> None:
    # S2: the OS answer's prefix passes the same validation (here: link-local).
    resolver = FakeResolver({(GLOBAL_V4, socket.AF_INET6): ["fe80::808:404"]})
    connector = FakeConnector()
    with pytest.raises(OSError):
        dial(GLOBAL_V4, resolver, connector)
    assert connector.dialled == [GLOBAL_V4]


def test_failed_hint_dial_drops_the_hint_and_next_attempt_rediscovers() -> None:
    # S3: hint -> failed synthesised dial -> next attempt asks ipv4only.arpa again.
    discovery = ("ipv4only.arpa", socket.AF_INET6)
    resolver = FakeResolver({discovery: ["2001:db8:64::c000:aa"]})
    dial(GLOBAL_V4, resolver, FakeConnector(), key="net-A")
    assert resolver.calls.count(discovery) == 1
    assert nat64.HINTS.get("net-A") is not None

    with pytest.raises(OSError):
        dial(GLOBAL_V4, resolver, FakeConnector(v6_ok=False), key="net-A")
    assert resolver.calls.count(discovery) == 1  # that attempt used the hint...
    assert nat64.HINTS.get("net-A") is None  # ...and dropped it on failure

    dial(GLOBAL_V4, resolver, FakeConnector(), key="net-A")
    assert resolver.calls.count(discovery) == 2


def test_discovered_prefix_is_cached_only_after_it_connects() -> None:
    resolver = FakeResolver({("ipv4only.arpa", socket.AF_INET6): ["2001:db8:64::c000:aa"]})
    with pytest.raises(OSError):
        dial(GLOBAL_V4, resolver, FakeConnector(v6_ok=False), key="net-A")
    assert nat64.HINTS.get("net-A") is None


def test_hostname_with_ipv4_default_route_makes_no_resolver_call() -> None:
    # M1: a failed dial to a NAME on a host with IPv4 costs no extra lookup.
    resolver = FakeResolver({("peer.example", socket.AF_INET): [GLOBAL_V4]})
    checked: list[str] = []
    connector = FakeConnector(v4_error=OSError(errno.ECONNREFUSED, "refused"))
    with pytest.raises(OSError) as raised:
        nat64.create_connection(
            ("peer.example", PORT),
            timeout=1.0,
            resolver=resolver,
            route_check=lambda a: checked.append(a) or True,
            key_reader=lambda: "k",
            connector=connector,
        )
    assert raised.value.errno == errno.ECONNREFUSED
    assert resolver.calls == []
    assert checked == [nat64._V4_ROUTE_KEY]


def test_discovery_prefers_the_prefix_both_well_known_addresses_agree_on() -> None:
    # N2 (RFC 7050 §3): the first answer reads as 192.0.0.170 at /96 AND at /32.
    # Only the /32 reading also explains the 192.0.0.171 answer, so it wins.
    answers = [
        ipaddress.IPv6Address("2001:db8:c000:aa::c000:aa"),
        ipaddress.IPv6Address("2001:db8:c000:ab::"),
    ]
    pref = nat64.prefix_from_discovery(answers)
    assert pref == nat64.Pref64(ipaddress.IPv6Address("2001:db8::"), 32)
    # One answer alone: nothing to compare, longest length first as before.
    alone = nat64.prefix_from_discovery(answers[:1])
    assert alone is not None and alone.length == 96


# --- round 2 remediation (60334 S1 residual, review R2-m1) -----------------------


def _lookup_workers() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "nat64-getaddrinfo"]


def _free_slots() -> int:
    """How many lookup slots are free right now (acquires and returns them)."""
    taken = 0
    while nat64._LOOKUP_SLOTS.acquire(blocking=False):
        taken += 1
    for _ in range(taken):
        nat64._LOOKUP_SLOTS.release()
    return taken


def _fallback_dial(resolver: FakeResolver, connector: FakeConnector, timeout: float) -> Any:
    return nat64.create_connection(
        (GLOBAL_V4, PORT),
        timeout=timeout,
        resolver=resolver,
        route_check=lambda _a: False,
        key_reader=lambda: "k",
        connector=connector,
    )


def test_full_lookup_cap_surfaces_the_original_error_at_once() -> None:
    # S1 residual / R2-m1: abandoned lookups on a hung resolver must not pile
    # up without bound, and a dial meeting a full cap must not wait for a slot.
    assert _free_slots() == nat64.MAX_LOOKUP_WORKERS
    hung = SlowResolver(30.0)
    original = OSError(errno.ENETUNREACH, "Network is unreachable")
    try:
        for _ in range(nat64.MAX_LOOKUP_WORKERS):
            with pytest.raises(OSError):
                _fallback_dial(hung, FakeConnector(v4_error=original), timeout=0.2)
        assert len(_lookup_workers()) == nat64.MAX_LOOKUP_WORKERS
        assert _free_slots() == 0
        calls_before = len(hung.calls)
        connector = FakeConnector(v4_error=original)
        started = time.monotonic()
        with pytest.raises(OSError) as raised:
            _fallback_dial(hung, connector, timeout=5.0)
        elapsed = time.monotonic() - started
        assert raised.value is original
        assert elapsed < 0.5, elapsed  # no wait for a slot, nor for the 5 s budget
        assert len(hung.calls) == calls_before  # no new lookup was admitted
        assert len(_lookup_workers()) <= nat64.MAX_LOOKUP_WORKERS
        assert connector.dialled == [GLOBAL_V4]
    finally:
        hung.release.set()
        for thread in _lookup_workers():
            thread.join(2.0)
    # Abandoned workers return their slots once their lookup ends.
    assert _free_slots() == nat64.MAX_LOOKUP_WORKERS
    resolver = FakeResolver({("ipv4only.arpa", socket.AF_INET6): ["64:ff9b::c000:aa"]})
    assert _fallback_dial(resolver, FakeConnector(), timeout=2.0) == "sock:64:ff9b::808:404"


def test_worker_start_failure_surfaces_the_original_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # S1 residual: "can't start new thread" means no fallback, never a
    # RuntimeError in place of the connect error, and the slot is returned.
    def refuse(self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(nat64.threading.Thread, "start", refuse)
    original = OSError(errno.ENETUNREACH, "Network is unreachable")
    resolver = FakeResolver({("ipv4only.arpa", socket.AF_INET6): ["64:ff9b::c000:aa"]})
    connector = FakeConnector(v4_error=original)
    with pytest.raises(OSError) as raised:
        _fallback_dial(resolver, connector, timeout=2.0)
    assert raised.value is original
    assert connector.dialled == [GLOBAL_V4]
    monkeypatch.undo()
    assert _free_slots() == nat64.MAX_LOOKUP_WORKERS


class SlowFirstConnector(TimedConnector):
    """The baseline dial spends ``delay`` seconds before failing, as a slow v4 connect would."""

    def __init__(self, delay: float, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.delay = delay

    def __call__(self, address: tuple[str, int], timeout: float | None = None) -> Any:
        if ":" not in address[0]:
            time.sleep(self.delay)
        return super().__call__(address, timeout)


def test_fallback_adds_no_time_beyond_the_remaining_budget() -> None:
    # Scoped guarantee: the initial dial keeps baseline create_connection
    # semantics (it gets the caller's timeout untouched); the fallback spends
    # only what that dial left, so the total stays within the caller's budget.
    original = OSError(errno.ENETUNREACH, "Network is unreachable")
    hung = SlowResolver(5.0)
    connector = SlowFirstConnector(0.7, v4_error=original)
    started = time.monotonic()
    try:
        with pytest.raises(OSError) as raised:
            _fallback_dial(hung, connector, timeout=1.0)
        elapsed = time.monotonic() - started
    finally:
        hung.release.set()
        for thread in _lookup_workers():
            thread.join(2.0)
    assert raised.value is original
    assert connector.timeouts[0] == 1.0  # baseline dial unchanged
    assert elapsed < 1.0 + 0.2, elapsed  # fallback ended at the remaining ~0.3 s
    assert connector.dialled == [GLOBAL_V4]


# --- IP-literal probes (#4260's hand-built socket) reach NAT64 via ``fallback`` --
#
# ``probe_candidates`` connects an IP literal on its own socket so it can stamp
# when the dial was issued (U3b); the convergence of this PR with #4260 routes
# that branch's LOCAL connect errors through ``nat64.fallback`` — an IPv4 literal
# on an IPv6-only host is the case the fallback exists for — while a timeout
# never tries it (a quiet peer on a dual-stack host, not a missing route).

LITERAL = f"{GLOBAL_V4}:{PORT}"
SYNTH = "64:ff9b::808:404"  # 8.8.4.4 under the RFC 6052 well-known prefix


class _ScriptedDialSocket:
    """``relay._new_dial_socket`` stand-in: no packet leaves; ``connect`` is scripted."""

    def __init__(self, connect: Any) -> None:
        self._connect = connect
        self.timeout: float | None = None

    def settimeout(self, timeout: float) -> None:
        self.timeout = timeout

    def connect(self, _address: Any) -> None:
        self._connect(self)

    def close(self) -> None:
        pass


class _FallbackSocket:
    """What the fake NAT64 connector hands back: a closable stand-in socket."""

    def __init__(self, host: str) -> None:
        self.host = host
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _literal_connect(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
    def connect(_sock: Any) -> None:
        raise error

    monkeypatch.setattr(relay, "_new_dial_socket", lambda _family: _ScriptedDialSocket(connect))


def _real_fallback_with_fake_prefix(
    monkeypatch: pytest.MonkeyPatch, *, delay: float = 0.0, v6_ok: bool = True
) -> list[dict[str, Any]]:
    """Wrap the REAL ``nat64.fallback`` with injected fakes (prefix via ipv4only.arpa,
    no IPv4 route, a v6 connector); returns the calls it saw."""
    real = nat64.fallback
    calls: list[dict[str, Any]] = []

    def connector(address: tuple[str, int], timeout: float | None = None) -> Any:
        time.sleep(delay)
        if not v6_ok:
            raise OSError(errno.ECONNREFUSED, "refused")
        return _FallbackSocket(address[0])

    def wrapped(host: str, port: int, original: OSError, **kwargs: Any) -> Any:
        calls.append({"host": host, "port": port, "original": original, **kwargs})
        return real(
            host,
            port,
            original,
            resolver=FakeResolver({("ipv4only.arpa", socket.AF_INET6): ["64:ff9b::c000:aa"]}),
            route_check=lambda _address: False,
            key_reader=lambda: "2001:db8:aaaa::/64",
            connector=connector,
            **kwargs,
        )

    monkeypatch.setattr(nat64, "fallback", wrapped)
    return calls


def test_ipv4_literal_no_route_uses_the_nat64_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    unreachable = OSError(errno.ENETUNREACH, "Network is unreachable")
    _literal_connect(monkeypatch, unreachable)
    calls = _real_fallback_with_fake_prefix(monkeypatch)
    started = time.monotonic()
    probe = relay.probe_candidates([LITERAL], deadline=started + 5.0, connect_cap=2.0)
    assert probe.winner == LITERAL
    assert isinstance(probe.sock, _FallbackSocket) and probe.sock.host == SYNTH
    assert [(row.connected, row.detail) for row in probe.attempts] == [(True, "ok")]
    # One call, with the ORIGINAL error and the connect's own deadline: no new budget.
    assert len(calls) == 1 and calls[0]["original"] is unreachable
    assert calls[0]["deadline"] is not None
    assert started < calls[0]["deadline"] <= started + 2.0 + 0.5
    assert 0.0 < calls[0]["timeout"] <= 2.0


def test_ipv4_literal_timeout_never_tries_nat64(monkeypatch: pytest.MonkeyPatch) -> None:
    _literal_connect(monkeypatch, TimeoutError("timed out"))
    calls = _real_fallback_with_fake_prefix(monkeypatch)
    probe = relay.probe_candidates(
        [LITERAL], deadline=time.monotonic() + 5.0, connect_cap=2.0, wait_all=True
    )
    assert calls == []
    assert probe.sock is None
    assert [row.detail for row in probe.attempts] == ["connect_failed:TimeoutError"]


def test_failed_nat64_fallback_reports_the_original_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # EHOSTUNREACH: if the fallback's own ECONNREFUSED leaked out, the detail
    # would read ConnectionRefusedError; the ORIGINAL error is what propagates.
    _literal_connect(monkeypatch, OSError(errno.EHOSTUNREACH, "No route to host"))
    calls = _real_fallback_with_fake_prefix(monkeypatch, v6_ok=False)
    probe = relay.probe_candidates(
        [LITERAL], deadline=time.monotonic() + 5.0, connect_cap=2.0, wait_all=True
    )
    assert len(calls) == 1
    assert probe.sock is None
    assert [row.detail for row in probe.attempts] == ["connect_failed:OSError"]
    assert probe.attempts[0].dial_silent is False


def test_ipv6_literal_errors_never_try_nat64(monkeypatch: pytest.MonkeyPatch) -> None:
    _literal_connect(monkeypatch, OSError(errno.ENETUNREACH, "Network is unreachable"))
    calls = _real_fallback_with_fake_prefix(monkeypatch)
    probe = relay.probe_candidates(
        ["[2001:db8::1]:4097"], deadline=time.monotonic() + 5.0, connect_cap=2.0, wait_all=True
    )
    assert calls == []
    assert [row.detail for row in probe.attempts] == ["connect_failed:OSError"]


def test_literal_probe_timing_covers_the_nat64_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The connector sleeps 0.2 s: the recorded dial must include that time, so
    # the latency (and the silence gate's ``waited``) see the whole attempt.
    _literal_connect(monkeypatch, OSError(errno.ENETUNREACH, "Network is unreachable"))
    _real_fallback_with_fake_prefix(monkeypatch, delay=0.2)
    probe = relay.probe_candidates([LITERAL], deadline=time.monotonic() + 5.0, connect_cap=2.0)
    assert probe.winner == LITERAL
    latency = probe.attempts[0].latency_ms
    assert latency is not None and latency >= 200.0, latency
