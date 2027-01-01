"""The serve process owns its scheduling. Never change the test runner's policy."""

from __future__ import annotations

import argparse
import ctypes
import sys
from typing import Any
from unittest.mock import Mock

import pytest

from local_operator import cli, services
from local_operator.server import desktop, serve_qos
from local_operator.session.runtime import standby


@pytest.mark.parametrize(
    ("platform", "reload", "install", "expected"),
    [
        ("darwin", False, False, ["policy", "arm", "serve"]),
        ("darwin", True, False, ["arm", "serve"]),
        ("darwin", False, True, ["install"]),
        ("linux", False, False, ["arm", "serve"]),
    ],
)
def test_only_serve_claims_policy_before_warming(
    monkeypatch: pytest.MonkeyPatch, platform: str, reload: bool, install: bool, expected: list[str]
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(serve_qos, "prioritize_serve_loop", lambda: calls.append("policy"))
    monkeypatch.setattr(standby, "arm_daemon_warming", lambda: calls.append("arm"))
    monkeypatch.setattr(cli, "serve_command", lambda *a, **kw: calls.append("serve") or 0)
    monkeypatch.setattr(
        services,
        "install_linux_serve_service",
        lambda port: calls.append("install") or {"lines": [], "ok": True},
    )
    args = argparse.Namespace(
        install_service=install, reload=reload, host="localhost", port=0, listener_fd=None
    )
    assert cli._dispatch_serve(args, None) == 0
    assert calls == expected


def test_serve_dispatch_arms_the_standby_warm_instead_of_forking_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The daemon's spare is warmed after readiness, never synchronously at dispatch.

    Forking it here put the standby's ~1.1 s interpreter import alongside the app
    import, the lifespan and the first click's open (observed spawning 4.72 s into
    the measured 0.136.11 serve move). The dispatch only ARMS the warm; the boot
    warmup coordinator starts it behind the first-paint gate.
    """
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(serve_qos, "prioritize_serve_loop", lambda: None)
    monkeypatch.setattr(standby, "_ARMED_DAEMON", [False])
    warmed: list[Any] = []
    monkeypatch.setattr(standby, "enable_warming", lambda **kw: warmed.append(kw))
    monkeypatch.setattr(cli, "serve_command", lambda *a, **kw: 0)
    args = argparse.Namespace(
        install_service=False, reload=False, host="localhost", port=0, listener_fd=None
    )
    assert cli._dispatch_serve(args, None) == 0
    assert warmed == [], "the daemon forked a standby during CLI dispatch"
    assert standby._ARMED_DAEMON == [True], "the dispatch must arm the post-readiness warm"


@pytest.mark.parametrize("case", ["foreign", "worker", "linux", "missing"])
def test_no_native_calls_outside_own_main_and_missing_api_is_optional(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    load = Mock(side_effect=OSError("unavailable"))
    monkeypatch.setattr(ctypes, "CDLL", load)
    monkeypatch.setattr(sys, "platform", "linux" if case == "linux" else "darwin")
    monkeypatch.setattr(
        desktop, "_relaunchable_argv", lambda: None if case == "foreign" else ["lop", "serve"]
    )
    if case == "worker":
        monkeypatch.setattr(serve_qos.threading, "main_thread", lambda: object())
    assert not serve_qos.prioritize_serve_loop()
    assert load.call_count == (1 if case == "missing" else 0)


@pytest.mark.parametrize(
    ("role", "qos", "relative", "failure", "expected"),
    [
        (0, 33, 0, "", [25, 7]),  # cold desktop child
        (7, 33, 0, "", [25]),  # exec inherited the task role, not the pthread request
        (0, 25, 0, "", [25, 7]),
        (0, 0, 0, "", [25, 7]),
        (2, 33, 0, "", []),  # OS-managed role
        (0, 21, 0, "", []),  # explicit lower request
        (0, 25, -1, "", []),
        (0, 33, 0, "read role", []),
        (0, 33, 0, "default only", []),
        (0, 33, 0, "read qos", []),
        (0, 33, 0, "set qos", [25]),
        (0, 33, 0, "ignored qos", [25]),
        (0, 33, 0, "role changed", [25]),
        (0, 33, 0, "set role", [25, 7]),
        (0, 33, 0, "ignored role", [25, 7]),
    ],
)
def test_thread_request_precedes_role_change_and_both_are_verified(
    role: int, qos: int, relative: int, failure: str, expected: list[int]
) -> None:
    # Simulate libSystem at its out-parameter boundary, including a kernel that
    # acknowledges a request without adopting it. No real policy calls on any OS.
    writes: list[int] = []
    task = ctypes.c_uint(42)
    lib = Mock()

    def read_role(port: Any, flavor: int, out: Any, count: Any, default: Any) -> int:
        assert port is task and flavor == 1 and count._obj.value == 1 and not default._obj.value
        out._obj.value = role
        default._obj.value = int(failure == "default only")
        return int(failure == "read role")

    def read_qos(thread: Any, out: Any, rel: Any) -> int:
        assert thread is lib.pthread_self.return_value
        out._obj.value, rel._obj.value = qos, relative
        return int(failure == "read qos")

    def set_qos(value: int, rel: int) -> int:
        nonlocal qos, role
        assert rel == 0
        writes.append(value)
        if failure == "role changed":
            role = 8
        if failure != "ignored qos":
            qos = value
        return int(failure == "set qos")

    def set_role(port: Any, flavor: int, value: Any, count: int) -> int:
        nonlocal role
        assert port is task and flavor == 1 and count == 1
        writes.append(value._obj.value)
        if failure != "ignored role":
            role = value._obj.value
        return int(failure == "set role")

    lib.task_policy_get.side_effect = read_role
    lib.pthread_get_qos_class_np.side_effect = read_qos
    lib.pthread_set_qos_class_self_np.side_effect = set_qos
    lib.task_policy_set.side_effect = set_role
    assert serve_qos._apply_policy(lib, task) is (bool(expected) and not failure)
    assert writes == expected


def test_prioritize_worker_thread_boundary_caching_and_error_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``prioritize_worker_thread`` runs only when serve QoS is active on darwin, caches symbol."""
    monkeypatch.setattr(serve_qos, "_SERVE_QOS_ACTIVE", False)
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS", None)
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS_CHECKED", False)

    cdll_spy = Mock()
    monkeypatch.setattr(ctypes, "CDLL", cdll_spy)
    monkeypatch.setattr(sys, "platform", "darwin")

    # 1. Inactive serve QoS -> complete no-op (zero ctypes calls).
    assert serve_qos.prioritize_worker_thread() is False
    assert cdll_spy.call_count == 0

    # 1b. prioritize_serve_loop() flips _SERVE_QOS_ACTIVE ONLY when _apply_policy succeeds.
    monkeypatch.setattr(desktop, "_relaunchable_argv", lambda: ["lop", "serve"])
    monkeypatch.setattr(ctypes.c_uint, "in_dll", staticmethod(lambda lib, name: ctypes.c_uint(7)))
    monkeypatch.setattr(serve_qos, "_apply_policy", lambda lib, task: False)
    assert serve_qos.prioritize_serve_loop() is False
    assert serve_qos._SERVE_QOS_ACTIVE is False
    monkeypatch.setattr(serve_qos, "_apply_policy", lambda lib, task: True)
    try:
        assert serve_qos.prioritize_serve_loop() is True
        assert serve_qos._SERVE_QOS_ACTIVE is True
    finally:
        serve_qos._uninstall_thread_bootstrap_hook()
    cdll_spy.reset_mock()

    # 2. Non-darwin even if active -> complete no-op (zero ctypes calls).
    monkeypatch.setattr(serve_qos, "_SERVE_QOS_ACTIVE", True)
    monkeypatch.setattr(sys, "platform", "linux")
    assert serve_qos.prioritize_worker_thread() is False
    assert cdll_spy.call_count == 0

    # 3. Active on darwin -> resolves CDLL(None) once, calls pthread_set_qos_class_self_np(0x19, 0).
    monkeypatch.setattr(sys, "platform", "darwin")
    lib = Mock()
    set_qos_calls: list[tuple[int, int]] = []

    def fake_set_qos(qos: int, rel: int) -> int:
        set_qos_calls.append((qos, rel))
        return 0

    lib.pthread_set_qos_class_self_np.side_effect = fake_set_qos
    cdll_spy.return_value = lib

    assert serve_qos.prioritize_worker_thread() is True
    assert serve_qos.prioritize_worker_thread() is True
    assert cdll_spy.call_count == 1
    assert set_qos_calls == [(serve_qos._USER_INITIATED, 0), (serve_qos._USER_INITIATED, 0)]
    assert lib.task_policy_set.call_count == 0

    # 4. Non-zero return or raised ctypes/OS error degrades cleanly to False without raising.
    lib.pthread_set_qos_class_self_np.side_effect = lambda qos, rel: 1
    assert serve_qos.prioritize_worker_thread() is False
    lib.pthread_set_qos_class_self_np.side_effect = OSError("kernel refused")
    assert serve_qos.prioritize_worker_thread() is False

    # 5. Missing symbol / CDLL failure caches None and returns False without raising.
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS", None)
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS_CHECKED", False)
    cdll_spy.reset_mock()
    cdll_spy.side_effect = OSError("unavailable")
    assert serve_qos.prioritize_worker_thread() is False
    assert serve_qos.prioritize_worker_thread() is False
    assert cdll_spy.call_count == 1


def test_latency_critical_pools_wire_prioritize_worker_thread_initializer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ALL 9 ServerExecutors pools + PeerGate pools invoke prioritize_worker_thread.

    Because CPython's GIL has no priority inheritance on macOS, every
    GIL-sharing serve pool must promote to ``QOS_CLASS_USER_INITIATED`` when
    ``_SERVE_QOS_ACTIVE=True`` and stay a strict no-op when ``False``.
    """
    import threading

    from local_operator.server import peer_check as pc
    from local_operator.server.utils import executors as executors_mod

    # 1. Verify wiring on all 9 ServerExecutors pools + both PeerGate pools.
    promoted_threads: list[str] = []

    def spy_prioritize() -> bool:
        promoted_threads.append(threading.current_thread().name)
        return False

    monkeypatch.setattr(serve_qos, "prioritize_worker_thread", spy_prioritize)
    monkeypatch.setattr(executors_mod, "prioritize_worker_thread", spy_prioritize)

    executors = executors_mod.ServerExecutors(
        interactive_workers=1,
        background_workers=1,
        snapshot_workers=1,
        meta_workers=1,
        search_workers=1,
        mesh_workers=1,
        frontend_apply_workers=1,
    )
    gate = pc.PeerGate(pc.GateStatus("enforcing", mechanism="fake"), None)
    check_pool, hint_pool = gate._executors()
    try:
        for pool in (
            executors.interactive,
            executors.health,
            executors.meta,
            executors.snapshot,
            executors.background,
            executors.buildwatch,
            executors.search,
            executors.mesh,
            executors.frontend_apply,
            check_pool,
            hint_pool,
        ):
            pool.submit(lambda: threading.current_thread().name).result(timeout=5.0)

        promoted_prefixes = {name.rsplit("_", 1)[0] for name in promoted_threads}
        assert promoted_prefixes == {
            "lop-io-fast",
            "lop-io-health",
            "lop-io-meta",
            "lop-io-snap",
            "lop-io-bg",
            "lop-io-buildwatch",
            "lop-io-search",
            "lop-io-mesh",
            "lop-io-frontend",
            "peer-uid-check",
            "peer-uid-hint",
        }
    finally:
        check_pool.shutdown(wait=True, cancel_futures=True)
        hint_pool.shutdown(wait=True, cancel_futures=True)
        executors.shutdown(wait=True, cancel_futures=True)

    # 2. Verify real prioritize_worker_thread promotes on darwin iff _SERVE_QOS_ACTIVE=True.
    monkeypatch.undo()
    qos_calls: list[tuple[str, int, int]] = []

    def fake_set_qos(qos: int, rel: int) -> int:
        qos_calls.append((threading.current_thread().name, qos, rel))
        return 0

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS", fake_set_qos)
    monkeypatch.setattr(serve_qos, "_WORKER_SET_QOS_CHECKED", True)

    for active in (False, True):
        qos_calls.clear()
        monkeypatch.setattr(serve_qos, "_SERVE_QOS_ACTIVE", active)
        ex = executors_mod.ServerExecutors(
            interactive_workers=1,
            background_workers=1,
            snapshot_workers=1,
            meta_workers=1,
            search_workers=1,
            mesh_workers=1,
            frontend_apply_workers=1,
        )
        try:
            for pool in (
                ex.interactive,
                ex.background,
                ex.snapshot,
                ex.meta,
                ex.health,
                ex.buildwatch,
                ex.search,
                ex.mesh,
                ex.frontend_apply,
            ):
                pool.submit(lambda: None).result(timeout=5.0)
        finally:
            ex.shutdown(wait=True, cancel_futures=True)
        if not active:
            assert qos_calls == []
        else:
            prefixes = {name.rsplit("_", 1)[0] for name, _, _ in qos_calls}
            assert prefixes == {
                "lop-io-fast",
                "lop-io-bg",
                "lop-io-snap",
                "lop-io-meta",
                "lop-io-health",
                "lop-io-buildwatch",
                "lop-io-search",
                "lop-io-mesh",
                "lop-io-frontend",
            }
            assert all(qos == serve_qos._USER_INITIATED and rel == 0 for _, qos, rel in qos_calls)


def test_mac_libproc_pid_tcp_pairs_zero_copy_parsing_ipv4_ipv6_and_mapped() -> None:
    """Zero-copy memoryview parser decodes IPv4, IPv6, and IPv4-mapped IPv6 identically."""
    import ipaddress
    import socket
    import struct
    import threading

    from local_operator.server import peer_check as pc

    lookup = object.__new__(pc.MacLibprocLookup)
    lookup._local = threading.local()

    # Build 4 synthetic FDs: 1 non-socket, 1 UDP socket, 1 IPv4 TCP match, 1 IPv4-mapped IPv6 match.
    fd_records = [
        (3, 1),  # non-socket -> skipped
        (4, pc._PROX_FDTYPE_SOCKET),  # non-TCP -> skipped
        (5, pc._PROX_FDTYPE_SOCKET),  # TCP IPv4 match
        (6, pc._PROX_FDTYPE_SOCKET),  # TCP IPv6 (::ffff:127.0.0.1) match
        (7, pc._PROX_FDTYPE_SOCKET),  # TCP pure IPv6 (::1) match
    ]

    def fake_pidinfo(pid: int, flavor: int, arg: int, buf: Any, size: int) -> int:
        assert pid == 999 and flavor == pc._PROC_PIDLISTFDS
        for idx, (fd, fdtype) in enumerate(fd_records):
            buf[idx][0] = fd
            buf[idx][1] = fdtype
        return len(fd_records) * 8

    def fake_fdinfo(pid: int, fd: int, flavor: int, sbuf: Any, size: int) -> int:
        assert flavor == pc._PROC_PIDFDSOCKETINFO and size == pc._SOCKET_FDINFO_SIZE
        view = memoryview(sbuf).cast("B")
        view[:] = bytes(size)
        if fd == 4:
            struct.pack_into("<i", view, pc._OFF_KIND, 1)  # not TCP
            return size
        struct.pack_into("<i", view, pc._OFF_KIND, pc._SOCKINFO_TCP)
        if fd == 5:
            struct.pack_into("<I", view, pc._OFF_LPORT, socket.htons(51001))
            struct.pack_into("<I", view, pc._OFF_FPORT, socket.htons(1111))
            view[pc._OFF_VFLAG] = pc._INI_IPV4
            view[pc._OFF_LADDR + 12 : pc._OFF_LADDR + 16] = bytes([127, 0, 0, 1])
            view[pc._OFF_FADDR + 12 : pc._OFF_FADDR + 16] = bytes([127, 0, 0, 1])
        elif fd == 6:
            struct.pack_into("<I", view, pc._OFF_LPORT, socket.htons(51002))
            struct.pack_into("<I", view, pc._OFF_FPORT, socket.htons(1111))
            view[pc._OFF_VFLAG] = 0x2  # IPv6 carrying ::ffff:127.0.0.1
            mapped = ipaddress.IPv6Address("::ffff:127.0.0.1").packed
            view[pc._OFF_LADDR : pc._OFF_LADDR + 16] = mapped
            view[pc._OFF_FADDR : pc._OFF_FADDR + 16] = mapped
        elif fd == 7:
            struct.pack_into("<I", view, pc._OFF_LPORT, socket.htons(51003))
            struct.pack_into("<I", view, pc._OFF_FPORT, socket.htons(1111))
            view[pc._OFF_VFLAG] = 0x2  # pure ::1
            v6 = ipaddress.IPv6Address("::1").packed
            view[pc._OFF_LADDR : pc._OFF_LADDR + 16] = v6
            view[pc._OFF_FADDR : pc._OFF_FADDR + 16] = v6
        return size

    lookup_any: Any = lookup
    lookup_any._pidinfo = fake_pidinfo
    lookup_any._fdinfo = fake_fdinfo

    pairs = list(
        lookup._pid_tcp_pairs(
            999,
            frozenset({(51001, 1111), (51002, 1111), (51003, 1111)}),
        )
    )
    assert pairs == [
        ((ipaddress.IPv4Address("127.0.0.1"), 51001), (ipaddress.IPv4Address("127.0.0.1"), 1111)),
        ((ipaddress.IPv4Address("127.0.0.1"), 51002), (ipaddress.IPv4Address("127.0.0.1"), 1111)),
        ((ipaddress.IPv6Address("::1"), 51003), (ipaddress.IPv6Address("::1"), 1111)),
    ]
