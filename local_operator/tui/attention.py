"""Positive host attention proof, sampled only for an outstanding completion.

Textual's initial app_focus=True is not evidence. cmux additionally remembers
selected surfaces in background windows, so selection alone is insufficient.
The caller runs this bounded probe off-loop and rechecks its render afterwards.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping
from functools import lru_cache
from typing import Any


def _json_command(command: list[str]) -> Any:
    result = subprocess.run(command, capture_output=True, text=True, timeout=2, check=True)
    return json.loads(result.stdout)


@lru_cache(maxsize=1)
def _discovered_socket() -> str:
    # Let the installed CLI own fallback resolution; paths vary by build/user.
    result = _json_command(["cmux", "--json", "rpc", "system.identify", "{}"])
    return str(result.get("socket_path") or "")


def _rpc(sock: socket.socket, method: str, params: dict[str, Any]) -> dict[str, Any]:
    request_id = uuid.uuid4().hex
    sock.sendall(
        (json.dumps({"id": request_id, "method": method, "params": params}) + "\n").encode()
    )
    data = bytearray()
    while b"\n" not in data:
        chunk = sock.recv(16384)
        if not chunk or len(data) + len(chunk) > 262144:
            raise ValueError("invalid cmux response")
        data.extend(chunk)
    reply = json.loads(data.split(b"\n", 1)[0])
    if reply.get("id") != request_id or reply.get("ok") is not True:
        raise ValueError("cmux RPC refused")
    result = reply.get("result")
    if not isinstance(result, dict):
        raise ValueError("invalid cmux result")
    return result


def terminal_is_foreground(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    surface = env.get("CMUX_SURFACE_ID")
    if not surface:
        # Non-cmux terminals use positively observed terminal focus reports.
        return not any(key.startswith("CMUX_") for key in env)
    if sys.platform != "darwin":
        return False
    try:
        app = _json_command(
            [
                "osascript",
                "-l",
                "JavaScript",
                "-e",
                "ObjC.import('AppKit'); var a=$.NSWorkspace.sharedWorkspace.frontmostApplication;"
                "JSON.stringify({bundle:ObjC.unwrap(a.bundleIdentifier),"
                "pid:Number(a.processIdentifier),"
                "active:Boolean(a.active),hidden:Boolean(a.hidden)})",
            ]
        )
        if app.get("bundle") != "com.cmuxterm.app" or not app.get("active") or app.get("hidden"):
            return False
        path = env.get("CMUX_SOCKET_PATH") or _discovered_socket()
        if not path:
            return False
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(1.0)
            sock.connect(path)
            # Darwin SDK sys/un.h: SOL_LOCAL=0, LOCAL_PEERPID=0x002.
            # The kernel proves this socket belongs to the frontmost instance;
            # another cmux instance's remembered focused surface proves nothing.
            if sock.getsockopt(0, 0x002) != app.get("pid"):
                return False
            windows = _rpc(sock, "window.list", {})
            selected = [
                window
                for window in windows.get("windows", [])
                if window.get("key") is True and window.get("visible") is True
            ]
            if len(selected) != 1:
                return False
            window = selected[0]
            state = _rpc(sock, "system.identify", {"window_id": window["id"]}).get("focused", {})
            return bool(
                state.get("window_id") == window["id"]
                and state.get("workspace_id") == window.get("selected_workspace_id")
                and state.get("surface_id") == surface
                and state.get("surface_type") == "terminal"
            )
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        _discovered_socket.cache_clear()
        return False


def focus_is_measurable(env: Mapping[str, str] | None = None) -> bool:
    """Whether :func:`terminal_is_foreground` MEASURES focus in this terminal.

    Stated as its own predicate because one caller uses it as a FENCE. The
    receipt contract only lets a completion be acknowledged by a foreground
    interface, and the probe is the sole machine-checkable evidence of that on
    macOS cmux. Elsewhere the probe answers from the environment instead of from
    a measurement -- with no `CMUX_SURFACE_ID` it returns True precisely when no
    `CMUX_*` variable is set, which says nothing about whether the terminal is
    in front of the user -- so a fence that trusted it would mark results read on
    a terminal sitting behind another window. Those terminals keep the stricter
    evidence: a real focus report from Textual. Same reason the probe refuses a
    surface id it cannot check on a non-darwin host.
    """
    env = os.environ if env is None else env
    return bool(env.get("CMUX_SURFACE_ID")) and sys.platform == "darwin"


#: Maximum time to finish viewing the EXACT completion witnessed at a key or
#: mouse-down edge. This is an expiry of token-bound evidence, not a foreground
#: grace period: an input for A must never authorize B, even a millisecond later.
#: A catalogue click may carry the already-observed token through asynchronous
#: transcript loading, but the result must still be visibly rendered at receipt.
#: Explicit blur and session switches revoke evidence; a measurable host retains
#: its independent foreground check. Quiet future results on unmeasurable hosts
#: require a fresh input or a genuine terminal focus report.
ATTENTION_INPUT_EVIDENCE_S = 120.0


def input_evidence_is_fresh(observed_at: float) -> bool:
    """Whether an input edge observed at ``observed_at`` still counts.

    Its own function because the caller re-asks the question across ``await``
    boundaries and after other evidence may have arrived, and because the window
    is only an additional fence: freshness cannot replace token identity.
    """
    return bool(observed_at) and (time.monotonic() - observed_at) <= ATTENTION_INPUT_EVIDENCE_S


def retained_receipt_settled(observed: Mapping[str, Any], settled: Any) -> bool:
    """A newer broad read is NOT evidence of reading exactly the old reply."""
    if not isinstance(settled, dict):
        return False
    reply = observed.get("human_unread")
    before = observed.get("revision")
    after = settled.get("revision")
    if not isinstance(before, list) or not isinstance(after, list):
        return False
    for revision in (before, after):
        if not (len(revision) == 2 and all(type(n) is int and n >= 0 for n in revision)):
            return False
    token = settled.get("completion_token")
    return bool(
        isinstance(reply, dict)
        and type(reply.get("sequence")) is int
        and before[1] < reply["sequence"] == after[1] < before[0] <= after[0]
        and observed.get("conversation_id")
        and settled.get("conversation_id") == observed.get("conversation_id")
        and settled.get("human_unread", False) is None
        and settled.get("unseen") is True
        and isinstance(token, str)
        and token
        and token != reply.get("completion_token")
    )
