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
        ("darwin", False, False, ["policy", "warm", "serve"]),
        ("darwin", True, False, ["warm", "serve"]),
        ("darwin", False, True, ["install"]),
        ("linux", False, False, ["warm", "serve"]),
    ],
)
def test_only_serve_claims_policy_before_warming(
    monkeypatch: pytest.MonkeyPatch, platform: str, reload: bool, install: bool, expected: list[str]
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(serve_qos, "prioritize_serve_loop", lambda: calls.append("policy"))
    monkeypatch.setattr(standby, "enable_warming", lambda daemon: calls.append("warm"))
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
