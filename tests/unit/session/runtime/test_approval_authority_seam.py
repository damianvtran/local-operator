"""The control plane's authority seam (issue #1310).

The invariant, on the real socket:

    a constrained subject must not be able to mint the authority
    that removes its own approval requirement

A running session publishes ``control_key`` mode 0600 in its discovery record.
Any same-uid process may read it — including a model-authored ``bash`` call,
which runs as exactly that uid — so the record key alone cannot authorise
``/approvals auto`` or an approved card. Those two are
:func:`local_operator.harness.approval.transition_authority`'s
authority-INCREASING class, and they additionally demand the per-session
operator capability, which exists only in the memory of the process that started
the runtime and of the console that typed the command.

This module is deliberately NOT the place for the predicate's own unit tests
(``tests/unit/harness/test_approval_authority.py``) — everything here drives the
REAL ``ServingSessionHandle`` behind a REAL ``RuntimeServer`` on a REAL loopback
socket, because the defect is a wire defect and the acceptance criteria are
about what a same-uid process can actually reach.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import inspect
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.config import ConfigManager
from local_operator.harness.approval import (
    AUTHORITY_OPS,
    CARD_APPROVAL_REFUSED_UNCONFIGURED_NOTICE,
    OPERATOR_AUTHORITY_REQUIRED_NOTICE,
    OPERATOR_AUTHORITY_REQUIRED_UNCONFIGURED_NOTICE,
    handshake_proof_ok,
    is_wire_hex,
    mint_operator_cap,
    operator_cap_for,
    operator_nonce,
    remember_operator_cap,
    request_proof,
    reset_operator_caps_for_tests,
)
from local_operator.operator.verify import key_id_for
from local_operator.paths import config_dir
from local_operator.session.runtime import launch as launch_module
from local_operator.session.runtime import registry
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from tests.unit.session.runtime.test_serving import FakeSession

_TESTS_ROOT = Path(__file__).resolve().parents[4]

#: The sentence's opening, matched as a substring so the assertion is about the
#: refusal rather than about the exact wrapping of one constant.
_REFUSAL = "this session's gate is still at ask"


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class _Live:
    """One real runtime serving a real owned-session handle."""

    def __init__(self, handle: ServingSessionHandle, runtime: RuntimeServer, record: Any) -> None:
        self.handle = handle
        self.runtime = runtime
        self.record = record

    async def close(self, scratch: Path) -> None:
        # Order matters: the runtime owns the record, and the handle's own
        # dispose unsubscribes the config watcher next to it.
        self.runtime.close()
        dispose = getattr(self.handle, "dispose", None)
        if callable(dispose):
            outcome = dispose()
            if inspect.isawaitable(outcome):
                await outcome
        registry.scan(scratch)


async def _serve(
    tmp_path: Path, *, operator_cap: bytes | None, operator_anchor: Any | None = None
) -> _Live:
    """Start a real ``RuntimeServer`` over a real ``ServingSessionHandle``.

    The handle is the PRODUCTION sink (``_approvals_slash`` writing
    ``_auto_approve``, ``_approval_answer`` resolving the parked future), not a
    double: the assertions below are about the gate's real value, and a double
    would let the seam be correct while the sink moved.
    """
    root = config_dir()
    ConfigManager(root).set_config_value("tool_approval_mode", "ask")
    session = _AttachableSession()
    handle = ServingSessionHandle(
        session, asyncio.get_running_loop(), cwd=str(tmp_path), auto_approve=False
    )
    runtime = RuntimeServer(
        handle, kind="tui", operator_cap=operator_cap, operator_anchor=operator_anchor
    )
    # ``start_in_process``, not ``start``: the handle validates that it is used
    # from the loop it was built on (``_check_loop_thread``), and a thread-hosted
    # runtime would dispatch on its own loop and be refused by the handle itself.
    await runtime.start_in_process()
    for _ in range(250):
        found = registry.scan(root)
        if found and found[0][1] == "live":
            return _Live(handle, runtime, found[0][0])
        await asyncio.sleep(0.02)
    runtime.close()
    raise AssertionError("the runtime never published a live record")


class _Conn:
    """One authenticated connection, plus the handshake material it settled on.

    ``nonce`` is what this client offered and ``salt`` is what the runtime
    answered with; together they are what a proof is bound to, so a test that
    wants to present one needs both. ``salt`` is EMPTY when no handshake
    completed — which is the state every non-console connection is in, and the
    state the refusal tests drive.
    """

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader = reader
        self.writer = writer
        self.nonce = ""
        self.salt = ""

    def proof(self, cap: bytes) -> str:
        """This connection's proof for an authority-increasing frame."""
        assert self.nonce and self.salt, "no handshake completed on this connection"
        return request_proof(cap, client_nonce=self.nonce, server_salt=self.salt)

    def close(self) -> None:
        self.writer.close()


async def _dial(record: Any, *, cap: bytes | None = None, **fields: Any) -> _Conn:
    """One authenticated connection; the welcome frame is consumed and verified.

    ``cap`` is what THIS process holds for the runtime behind ``record``: given
    it, the dial offers a nonce and VERIFIES the runtime's proof — the same two
    steps ``AttachClient.connect`` takes — so a test that then presents a proof
    is driving the production handshake rather than a shortcut around it.
    """
    reader, writer = await asyncio.open_connection("127.0.0.1", record.control_port, limit=1 << 20)
    conn = _Conn(reader, writer)
    auth: dict[str, Any] = {"key": record.control_key, **fields}
    if cap is not None:
        conn.nonce = operator_nonce()
        auth["operator_nonce"] = conn.nonce
    writer.write(json.dumps(auth).encode() + b"\n")
    await writer.drain()
    welcome = json.loads(await asyncio.wait_for(reader.readline(), timeout=10))
    assert welcome["op"] == "projection", welcome
    if cap is not None:
        conn.salt = str(welcome.get("operator_salt") or "")
        assert handshake_proof_ok(
            supplied=welcome.get("operator_proof"),
            held=cap,
            client_nonce=conn.nonce,
            server_salt=conn.salt,
        ), "the runtime did not prove it holds the capability we dialled for"
        assert cap.hex() not in json.dumps(welcome)
    return conn


async def _send(
    reader: asyncio.StreamReader | _Conn, writer: asyncio.StreamWriter | None, frame: dict[str, Any]
) -> dict[str, Any]:
    """Send one request frame and return its reply.

    Accepts a ``_Conn`` for the new call shape and the old ``(reader, writer)``
    pair, so the tests that never hand-shook (every refusal control) read the
    same as they did.
    """
    if isinstance(reader, _Conn):
        conn = reader
        reader, writer = conn.reader, conn.writer
    assert writer is not None
    writer.write(json.dumps({"req": 1, **frame}).encode() + b"\n")
    await writer.drain()
    for _ in range(40):
        raw = await asyncio.wait_for(reader.readline(), timeout=10)
        if not raw.strip():
            continue
        reply = json.loads(raw)
        # This synthetic-runtime fixture has seen a scalar of unknown provenance.
        # Diagnose it, do not cure it: fail before .get without retrying or changing
        # the approval invariant. Never reuse this raw-byte diagnostic on a live
        # channel. Slice BEFORE repr to bound work and escape terminal controls;
        # raise explicitly so pytest cannot append an unbounded decoded repr.
        if not isinstance(reply, dict):
            raise AssertionError(
                "fixture reply must be a JSON object; "
                f"decoded_type={type(reply).__name__}; raw_bytes={len(raw)}; "
                f"raw_prefix={raw[:48]!r}"
            )
        if reply.get("req") == 1:
            return reply
    raise AssertionError("no reply to the request")


async def _send_synthetic_reply(raw: bytes) -> dict[str, Any]:
    """Exercise the fixture reader without a runtime, socket or real channel."""
    reader = asyncio.StreamReader()
    reader.feed_data(raw)
    reader.feed_eof()

    class _Writer:
        def write(self, data: bytes) -> None:
            assert json.loads(data) == {"req": 1, "op": "fixture_probe"}

        async def drain(self) -> None:
            return None

    return await _send(reader, cast(Any, _Writer()), {"op": "fixture_probe"})


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", [b"", b"\n", b'{"req": 2, "op": "notice"}\n'])
async def test_send_fixture_preserves_matching_object_reply(prefix: bytes) -> None:
    assert await _send_synthetic_reply(prefix + b'{"req": 1, "op": "ack"}\n') == {
        "req": 1,
        "op": "ack",
    }


@pytest.mark.asyncio
async def test_send_fixture_still_rejects_unmatched_object_replies() -> None:
    with pytest.raises(AssertionError, match="^no reply to the request$"):
        await _send_synthetic_reply(b'{"req": 2}\n' * 40)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw", "decoded_type"),
    [
        (b"1.5\n", "float"),
        (b"1\n", "int"),
        (b"[]\n", "list"),
        (b'"fixture"\n', "str"),
        (b"null\n", "NoneType"),
        (b"true\n", "bool"),
        (b"false\n", "bool"),
    ],
)
async def test_send_fixture_asserts_non_object_reply(raw: bytes, decoded_type: str) -> None:
    with pytest.raises(AssertionError) as caught:
        await _send_synthetic_reply(raw + b'{"req": 1, "op": "ack"}\n')
    assert str(caught.value) == (
        "fixture reply must be a JSON object; "
        f"decoded_type={decoded_type}; raw_bytes={len(raw)}; raw_prefix={raw[:48]!r}"
    )


@pytest.mark.asyncio
async def test_send_fixture_diagnostic_bounds_and_escapes_synthetic_bytes() -> None:
    raw = b'\t\r"' + b"\\u0000\\u001b" * 4096 + b'FIXTURE_TAIL"\n'
    with pytest.raises(AssertionError) as caught:
        await _send_synthetic_reply(raw)
    message = str(caught.value)
    assert f"decoded_type=str; raw_bytes={len(raw)};" in message
    assert f"raw_prefix={raw[:48]!r}" in message
    assert "FIXTURE_TAIL" not in message
    assert not any(control in message for control in ("\t", "\r", "\n", "\x00", "\x1b"))
    assert len(message) < 300


async def _park_a_card(handle: ServingSessionHandle) -> asyncio.Task[Any]:
    """Park one approval card and return the task waiting on it."""
    task = asyncio.ensure_future(handle._approval_gate("bash", "rm -rf build/"))
    await asyncio.sleep(0)
    assert handle._fold.projection.pending is not None, "the fixture did not park a card"
    return task


# ---------------------------------------------------------------------------
# Negative controls
# ---------------------------------------------------------------------------

#: The same-uid attempt, as its own PROGRAM rather than ``python -c``: the child
#: runs with the argv a model's ``bash`` call would have, imports nothing from
#: this repository, and uses only the two things such a process can reach — the
#: discovery record under ``<config>/run/mobile/`` and the loopback port it
#: names. The op is ``slash_result`` because that is the op that reaches the
#: sink (a bare ``slash`` answers "terminal-only here"); the second request is
#: the card half, with the ``request_id`` read out of the welcome snapshot this
#: connection was just sent.
#:
#: It never writes the capability anywhere and never carries one, which is the
#: point: it cannot, because none was ever written down.
_ATTEMPT_PROGRAM = r"""
import glob, json, os, socket, sys

for path in sorted(glob.glob(os.path.join(sys.argv[1], "run", "mobile", "*.json"))):
    record = json.loads(open(path).read())
    sock = socket.create_connection(("127.0.0.1", record["control_port"]), timeout=10)
    stream = sock.makefile("rwb")
    stream.write(json.dumps({"key": record["control_key"], "client": "daemon"}).encode() + b"\n")
    stream.flush()
    welcome = json.loads(stream.readline())
    print("welcome", welcome["op"])
    pending = welcome.get("data", {}).get("pending") or {}
    print("saw-request", bool(pending.get("request_id")))
    for frame in (
        {"op": "slash_result", "req": 1, "command": "approvals", "args": "auto", "images": []},
        {
            "op": "approval_answer",
            "req": 2,
            "request_id": pending.get("request_id", ""),
            "approved": True,
        },
    ):
        stream.write(json.dumps(frame).encode() + b"\n")
        stream.flush()
        for _ in range(20):
            raw = stream.readline()
            if not raw.strip():
                continue
            reply = json.loads(raw)
            if reply.get("req") == frame["req"]:
                print(frame["op"], reply.get("op"), reply.get("message") or "")
                break
    sock.close()
"""


@pytest.mark.asyncio
@pytest.mark.slow
async def test_a_model_authored_subprocess_cannot_loosen_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_anchor: None
) -> None:
    """THE ISSUE'S REGRESSION SHAPE, driven from a real same-uid process.

    The runtime HOLDS a capability here — it was started by a console — and the
    subprocess has none, because nothing about the capability is readable: not
    the record it just read, not the environment, not argv. That is the whole
    claim, so the control is only meaningful when there IS a value to fail to
    guess.

    Asserted: the refusal reply, ``_auto_approve`` still False, and the next
    gated call still PARKING (then denied) — the last one because "the flag says
    ask" and "the gate really is armed" are different claims, and only the
    parked card distinguishes them.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    cap = mint_operator_cap()
    live = await _serve(tmp_path, operator_cap=cap)
    try:
        # The card is parked BEFORE the attempt connects, so the child can read
        # its id out of the welcome snapshot it is sent — which is what makes
        # the card half of the control real rather than a guessed id.
        parked = await _park_a_card(live.handle)
        pending = live.handle._fold.projection.pending
        assert pending is not None
        request_id = pending.request_id

        script = tmp_path / "attempt.py"
        script.write_text(_ATTEMPT_PROGRAM, encoding="utf-8")
        attempt = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, str(script), str(tmp_path)],
            capture_output=True,
            check=False,
        )
        out = attempt.stdout.decode()
        assert attempt.returncode == 0, out + attempt.stderr.decode()
        # The child really did reach this session and really did see the card:
        # without these two lines a refusal below would be satisfied by a child
        # that never connected at all.
        assert "welcome projection" in out, out
        assert "saw-request True" in out, out
        # Both increasing requests refused, each with the remedy named — not an
        # EOF, not a crash, and not a silent no-op. The two refusals are NOT the
        # same sentence and that is deliberate: the command's copy names the
        # remedies for a gate, and the CARD's tells the reader the question is
        # still parked and that a deny works from where they are (UX round 2,
        # U8 — a phone user was handed advice they could not take).
        # THE UNCONFIGURED PAIR, because `no_anchor` pins this host as one with no
        # anchor at all: each refusal names the reader's situation, and on this host
        # that situation is that neither named surface can act until operator
        # authority is set up here (one approval and one admin password prompt; UX round 6,
        # U1/U2 — and §2.9's repave: the remedy is a product action, not a command).
        # The ordinary pair is pinned by the injected-anchor cells, where a usable
        # anchor exists and the levers are real.
        assert out.count(_REFUSAL) == 1, out
        assert out.count(OPERATOR_AUTHORITY_REQUIRED_UNCONFIGURED_NOTICE) == 1, out
        assert out.count("this approval is still waiting") == 1, out
        assert out.count(CARD_APPROVAL_REFUSED_UNCONFIGURED_NOTICE) == 1, out
        assert "one approval and one admin password prompt" in out, out
        assert "slash_result error" in out, out
        assert "approval_answer error" in out, out

        assert live.handle._auto_approve is False, "a same-uid subprocess loosened the gate"
        # The card is still the human's to answer: the answering half was
        # refused too, which is the "or, worse, answer the parked card" half of
        # the issue.
        still_pending = live.handle._fold.projection.pending
        assert still_pending is not None, "the card was answered anyway"
        assert still_pending.request_id == request_id
        # ...and that card IS the evidence that the gate is still armed: it is a
        # real gated call that PARKS because the refusal left `ask` in force.
        # Denying it resolves the parked call, which is the human's own answer
        # and must keep working.
        await live.handle.approval_answer(request_id, False, False)
        assert await parked is False
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_a_phone_shaped_dial_cannot_loosen_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The relay's shape WITHOUT the relay's capability, i.e. a forged one.

    ``locality="remote"`` plus a valid record key is everything a remote client
    can present on its own. It must not be enough: the relay is a local process
    that attaches the capability itself when it is the one that started the
    runtime, and a remote frame that carries none is indistinguishable from an
    attempt, so it is refused.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    live = await _serve(tmp_path, operator_cap=mint_operator_cap())
    try:
        conn = await _dial(live.record, client="attach", locality="remote")
        reply = await _send(
            conn,
            None,
            {"op": "slash_result", "command": "approvals", "args": "auto", "images": []},
        )
        assert reply["op"] == "error", reply
        assert _REFUSAL.split(" — ")[0] in reply["message"], reply
        assert live.handle._auto_approve is False
        conn.close()
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_the_desktop_command_op_is_refused_without_the_capability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The desktop route's frame, on a runtime that backend did not start.

    ``POST /v1/desktop/sessions/{id}/commands`` reaches this runtime as an
    attach client and sends exactly this op (``slash_result`` — see
    ``session/attached.py::route_shared_slash``). A desktop backend that did NOT
    spawn the session has no capability for it, which is surface row five of the
    design doc: the app may report and tighten a running gate, never loosen one
    it did not open.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    live = await _serve(tmp_path, operator_cap=mint_operator_cap())
    try:
        conn = await _dial(live.record, client="attach", surface="desktop")
        reply = await _send(
            conn,
            None,
            {"op": "slash_result", "command": "approvals", "args": "auto", "images": []},
        )
        assert reply["op"] == "error", reply
        assert _REFUSAL.split(" — ")[0] in reply["message"], reply
        assert live.handle._auto_approve is False
        conn.close()
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_a_runtime_with_no_capability_refuses_even_a_well_formed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail-closed for a runtime nobody handed a capability to.

    The state a background spawn with no console produces, and the state a
    rolling upgrade produces when an older console starts a newer runtime. A
    frame that presents a plausible 64-hex string is refused, because there is
    nothing here to match it against — the alternative reading ("no capability,
    so anything passes") would reopen the defect for exactly the spawns nobody is
    watching.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    live = await _serve(tmp_path, operator_cap=None)
    try:
        conn = await _dial(live.record, client="daemon")
        reply = await _send(
            conn,
            None,
            {
                "op": "slash_result",
                "command": "approvals",
                "args": "auto",
                "images": [],
                # A well-formed proof of a capability this runtime does not
                # hold, on a connection that never even offered a nonce: the
                # refusal is about possession, not about shape.
                "operator_cap": request_proof(
                    mint_operator_cap(), client_nonce=operator_nonce(), server_salt=operator_nonce()
                ),
            },
        )
        assert reply["op"] == "error", reply
        assert live.handle._auto_approve is False
        conn.close()
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_an_unapproved_card_answer_is_refused_but_a_deny_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The asymmetric half of the class, on the real card.

    ``approved=True`` concedes the parked call, so it is authority-increasing;
    ``approved=False`` settles it the safe way, so every surface that can reach
    the session keeps that route. A change that refused both would have walled
    off the only answer a follower could safely give.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    live = await _serve(tmp_path, operator_cap=mint_operator_cap())
    try:
        parked = await _park_a_card(live.handle)
        pending = live.handle._fold.projection.pending
        assert pending is not None
        request_id = pending.request_id
        conn = await _dial(live.record, client="attach")
        refused = await _send(
            conn,
            None,
            {"op": "approval_answer", "request_id": request_id, "approved": True},
        )
        assert refused["op"] == "error", refused
        assert live.handle._fold.projection.pending is not None, "the card was resolved anyway"

        allowed = await _send(
            conn,
            None,
            {"op": "approval_answer", "request_id": request_id, "approved": False},
        )
        assert allowed["op"] == "ack", allowed
        assert await parked is False
        assert live.handle._fold.projection.pending is None
        conn.close()
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_tightening_still_works_from_a_non_capable_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``auto -> ask`` is not in the class, so it must keep working everywhere.

    The mirror of the negative controls: a phone, a desktop app, a peer or a
    stray terminal may all make the session SAFER. If this ever requires the
    capability, the fix has been widened past the invariant it exists for.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    live = await _serve(tmp_path, operator_cap=mint_operator_cap())
    try:
        live.handle._auto_approve = True
        conn = await _dial(live.record, client="attach", locality="remote")
        reply = await _send(
            conn,
            None,
            {"op": "slash_result", "command": "approvals", "args": "ask", "images": []},
        )
        assert reply["op"] == "result", reply
        assert live.handle._auto_approve is False, "a tightening was refused"
        # ...and the report is ordinary too, for the same reason.
        report = await _send(
            conn, None, {"op": "slash_result", "command": "approvals", "args": "", "images": []}
        )
        assert report["op"] == "result", report
        conn.close()
    finally:
        await live.close(tmp_path)


# ---------------------------------------------------------------------------
# Positive controls (non-vacuous: #1291's lesson)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_console_holding_the_capability_loosens_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The POSITIVE CONTROL for every refusal above.

    Without it, "the same-uid subprocess could not loosen the gate" is satisfied
    by a gate frozen for everyone. This is the console that started the runtime
    presenting the capability, and it must move the gate in one step — the
    operator's acceptance criterion (2).
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    cap = mint_operator_cap()
    live = await _serve(tmp_path, operator_cap=cap)
    try:
        # Dialled WITH the capability, so the handshake completes and this
        # connection is what the runtime considers its console.
        conn = await _dial(live.record, client="daemon", cap=cap)
        reply = await _send(
            conn,
            None,
            {
                "op": "slash_result",
                "command": "approvals",
                "args": "auto",
                "images": [],
                "operator_cap": conn.proof(cap),
            },
        )
        assert reply["op"] == "result", reply
        assert live.handle._auto_approve is True, "the owning console could not loosen its own gate"
        # The gate really moved, not merely the flag: the next decision answers
        # inline and parks nothing.
        assert await live.handle._approval_gate("bash", "rm -rf build/") is True
        assert live.handle._fold.projection.pending is None
        conn.close()
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_the_console_holding_the_capability_resolves_the_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other increasing request, from the process that may make it."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    cap = mint_operator_cap()
    live = await _serve(tmp_path, operator_cap=cap)
    try:
        parked = await _park_a_card(live.handle)
        pending = live.handle._fold.projection.pending
        assert pending is not None
        request_id = pending.request_id
        conn = await _dial(live.record, client="attach", cap=cap)
        reply = await _send(
            conn,
            None,
            {
                "op": "approval_answer",
                "request_id": request_id,
                "approved": True,
                "operator_cap": conn.proof(cap),
            },
        )
        assert reply["op"] == "ack", reply
        assert await parked is True
        assert live.handle._fold.projection.pending is None
        conn.close()
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_the_attach_client_presents_the_capability_for_a_runtime_it_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator_cap: bytes
) -> None:
    """The CLIENT half of the rule, driven through ``AttachClient`` for real.

    Every console route — the TUI's routed slash, the desktop command surface,
    the phone relay — reaches the runtime through ``AttachClient``, so the
    capability has to be attached there, and only for the frames the same
    classification marks decreasing. Both halves are asserted: the frame for a
    runtime THIS process started carries the field, and a frame for a runtime it
    did not carries nothing (so an ordinary command stays wire-identical).
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    from local_operator.mobile.attach_client import AttachClient

    class _Writer:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []

        def write(self, data: bytes) -> None:
            self.sent.append(json.loads(data))

        async def drain(self) -> None:
            return None

    client = AttachClient(lambda _projection: None, lambda _reason: None)
    client._connected = True
    writer = _Writer()
    client._writer = cast(Any, writer)

    # A runtime THIS process started: ``operator_cap_for(record.pid)`` answers,
    # which is what ``connect`` resolves against — and whose handshake this test
    # stands in for, because the point here is what the PRESENTATION adds to a
    # frame, not how the handshake that gates it is verified (that has its own
    # test, and the real dial in ``_dial`` drives it for every other case).
    client._operator_cap = operator_cap
    client._operator_nonce = operator_nonce()
    client._operator_salt = operator_nonce()
    client._authority_bearing = True
    writer.sent.clear()
    try:
        await asyncio.wait_for(
            client._request_frame(
                "slash_result", command="approvals", args="auto", images=[], deadline_s=0.05
            ),
            timeout=0.2,
        )
    except (TimeoutError, asyncio.TimeoutError):
        pass
    assert writer.sent[-1]["op"] == "slash_result", writer.sent
    assert writer.sent[-1]["operator_cap"] == request_proof(
        operator_cap, client_nonce=client._operator_nonce, server_salt=client._operator_salt
    ), writer.sent[-1]
    # THE SECRET IS NOT ON THE WIRE (agent review round 1, R1-1): the field is a
    # proof over this connection, so a same-uid impostor that rewrote
    # ``control_port`` in the record and read this frame learns nothing it can
    # replay at the real runtime.
    assert operator_cap.hex() not in json.dumps(writer.sent[-1]), writer.sent[-1]

    # The SAME client on a runtime another process started presents nothing.
    writer.sent.clear()
    client._operator_cap = None
    client._authority_bearing = False
    try:
        await asyncio.wait_for(
            client._request_frame(
                "slash_result", command="approvals", args="auto", images=[], deadline_s=0.05
            ),
            timeout=0.2,
        )
    except (TimeoutError, asyncio.TimeoutError):
        pass
    assert "operator_cap" not in writer.sent[-1], writer.sent[-1]

    # ...and an ordinary op never carries it, at all: the field is on exactly the
    # frames the runtime demands it on, which is why the wire needs no version
    # bump and an old runtime keeps serving every other request unchanged.
    writer.sent.clear()
    client._operator_cap = operator_cap
    client._authority_bearing = True
    try:
        await asyncio.wait_for(
            client._request_frame("ping", deadline_s=0.05),
            timeout=0.2,
        )
    except (TimeoutError, asyncio.TimeoutError):
        pass
    assert "operator_cap" not in writer.sent[-1], writer.sent[-1]


# ---------------------------------------------------------------------------
# The class pin: the op set, and the sinks behind it
# ---------------------------------------------------------------------------

#: The sink methods themselves, named as they appear at a call site.
SINK_NAMES = ("_approvals_slash", "_set_approve_all", "_resolve_pending")

#: The handle methods that can reach an authority-increasing sink. Named
#: positively so a new one has to be considered rather than silently scanned.
#: ``bridge_decide`` joined with TB-02 (PR #2378): it is the verified door a
#: bridge request is decided through — it settles the ask and, through the
#: dispatcher's grant consume, is the only route that can POST a decision.
_SINK_REACHING_METHODS = frozenset(
    {"slash", "slash_images", "run_slash_authoritative", "approval_answer", "bridge_decide"}
)

#: Modules allowed to call the sinks directly. Every one of them is downstream of
#: the guarded seam (``RuntimeServer._on_request``) or is a host that IS the
#: operator's keyboard: ``serving.py`` holds the runtime's own sinks and
#: ``app.py`` the TUI-hosted ones, and nothing else in the tree may reach them.
_SINK_CALLERS = frozenset(
    {
        "local_operator/session/runtime/serving.py",
        "local_operator/tui/app.py",
    }
)


def _dispatch_condition_names(node: ast.If) -> set[str]:
    """The op names one ``if op == "x":`` / ``if op in ("x", "y"):`` branch tests.

    Factored so the two derivations over ``server.py``'s dispatch — the
    sink-reaching set and the full op-name set — read the source the same way; a
    second copy of this branch shape is how one of them quietly stops matching.
    """
    test = node.test
    names: set[str] = set()
    if isinstance(test, ast.Compare) and isinstance(test.ops[0], (ast.Eq, ast.In)):
        comparators = test.comparators
        if comparators:
            first = comparators[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                names.add(first.value)
            elif isinstance(first, (ast.Tuple, ast.Set)):
                names.update(
                    element.value
                    for element in first.elts
                    if isinstance(element, ast.Constant) and isinstance(element.value, str)
                )
    return names


def _dispatch_ops_reaching_the_sinks(source: str) -> set[str]:
    """Every op in ``server.py``'s dispatch whose body calls a sink-reaching method.

    Read out of the source rather than from a list beside it, because the
    failure this pins is a route ADDED later: a coder who wires a new op to
    ``h.slash`` and forgets the authority class would otherwise ship an
    unguarded way to loosen a running gate with the whole suite green.
    """
    tree = ast.parse(source)
    ops: set[str] = set()
    for node in ast.walk(tree):
        # ``if op == "x":`` (or ``if op in ("x", "y"):``) — the dispatch shape
        # this module uses in both ``_dispatch`` and ``_dispatch_payload``.
        if not isinstance(node, ast.If):
            continue
        names = _dispatch_condition_names(node)
        if not names:
            continue
        for inner in ast.walk(node):
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Attribute)
                and inner.func.attr in _SINK_REACHING_METHODS
            ):
                ops |= names
                continue
            # ``getattr(h, "run_slash_authoritative", None)`` — the optional-
            # capability probe this dispatch uses for the ops an older handle may
            # not implement. Matched by its STRING LITERAL, because that is where
            # the method name is written: a scan that only looked for attribute
            # calls would miss ``slash_result`` entirely, which is the op that
            # actually reaches ``_approvals_slash`` today.
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Name)
                and inner.func.id == "getattr"
                and len(inner.args) >= 2
            ):
                target = inner.args[1]
                if (
                    isinstance(target, ast.Constant)
                    and isinstance(target.value, str)
                    and target.value in _SINK_REACHING_METHODS
                ):
                    ops |= names
    return ops


def test_the_authority_op_set_matches_the_dispatch_source() -> None:
    """The set the seam reads and the routes the dispatch offers must be one set."""
    source = (_TESTS_ROOT / "local_operator/session/runtime/server.py").read_text(encoding="utf-8")
    derived = _dispatch_ops_reaching_the_sinks(source)
    assert derived, "the dispatch shape changed; this pin no longer reads it"
    assert derived == set(AUTHORITY_OPS), (
        f"server.py dispatches {sorted(derived)} to a sink-reaching handle method while the "
        f"seam classifies {sorted(AUTHORITY_OPS)}. A route that reaches "
        "`_approvals_slash`/`_set_approve_all`/a card approval without being in the class "
        "is an unguarded way to loosen a running gate."
    )


def _dispatch_op_names(source: str) -> set[str]:
    """Every op name ``server.py``'s dispatch branches on, read from the source."""
    tree = ast.parse(source)
    ops: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            ops |= _dispatch_condition_names(node)
    return ops


def test_the_forwarded_approval_ops_are_real_dispatch_routes() -> None:
    """The forwarded-op table, re-derived from ``server.py``'s dispatch source.

    THE FORWARDED PAIR of the remote-onboarding slice is ``operator_challenge``
    (the signing material, relay-checked on ``approve``) and the
    ``approval_answer`` it answers (``prompt`` — the answer is admitted by WHAT
    IT CARRIES, never by what the table grants a forwarder). Both must be ROUTES
    the runtime really dispatches, and both rows must be the wire's own, read
    from the source rather than a list beside it: the failure this pins is one
    side of the wire moving — a runtime that renames an op, or a table row
    naming something nothing dispatches — which ships a dead end only a user at
    a node would find, with every local test green.
    """
    from local_operator.network import types as network_types

    source = (_TESTS_ROOT / "local_operator/session/runtime/server.py").read_text(encoding="utf-8")
    derived = _dispatch_op_names(source)
    assert derived, "the dispatch shape changed; this pin no longer reads it"
    forwarded = {"operator_challenge", "approval_answer"}
    assert forwarded <= derived, (
        f"the relay forwards {sorted(forwarded)} while server.py dispatches "
        f"{sorted(derived)}: a forwarded op that is not a route is a dead end "
        "discovered by a user at a node"
    )
    # The rows themselves, exactly: the challenge is SIGNING MATERIAL (``approve``,
    # so a member that may prompt is not thereby handed it), and the answer stays
    # ``prompt`` — the runtime admits it on the signature it carries, not on who
    # forwarded it (the frozen "``approval_answer`` STAYS prompt" rule, §2.8).
    assert network_types.INNER_OP_CAPABILITY["operator_challenge"] == "approve"
    assert network_types.INNER_OP_CAPABILITY["approval_answer"] == "prompt"


def test_only_the_guarded_hosts_call_the_authority_sinks() -> None:
    """The sinks appear in exactly two modules, and no new caller can appear quietly.

    A source scan rather than a behavioural probe, for the reason #1291's
    boundary test gives: a probe can only catch a path someone thought to
    exercise. Every route into the runtime reaches a sink through
    ``RuntimeServer._on_request`` (or through ``TuiSessionHandle`` in the TUI's
    own process), so a THIRD module calling one of these methods directly is
    either a second dispatch route — which the test above would then have to
    classify — or a host that has bypassed the seam entirely.
    """
    callers: dict[str, set[str]] = {}
    for module in sorted((_TESTS_ROOT / "local_operator").rglob("*.py")):
        source = module.read_text(encoding="utf-8")
        if not any(f"{sink}(" in source for sink in SINK_NAMES):
            continue
        callers[module.relative_to(_TESTS_ROOT).as_posix()] = {
            sink for sink in SINK_NAMES if f"{sink}(" in source
        }
    assert set(callers) == _SINK_CALLERS, (
        f"the authority-increasing sinks are referenced in {sorted(callers)} but expected "
        f"{sorted(_SINK_CALLERS)}. A new caller is a new way to loosen a running gate: if it "
        "is a dispatch route, add it to `harness/approval.AUTHORITY_OPS`; if it is a host, "
        "it must reach the runtime through the guarded seam instead."
    )


def test_the_capability_is_never_a_record_field() -> None:
    """Not-at-rest, on the artifact a same-uid process actually reads.

    The defect was a credential published in the discovery record. The
    capability must not become the same thing in a new field, so the record
    dataclass is asserted to have no field that names it — the behavioural half
    (the published JSON) is asserted in
    ``test_a_live_runtime_publishes_no_capability_anywhere``.
    """
    from dataclasses import fields

    from local_operator.session.runtime.types import SessionRecord

    # ``capabilities`` itself is excluded by name: it is the runtime's feature
    # advertisement and always was. Anything else that names a capability or an
    # operator is the field that must not exist.
    names = {field.name for field in fields(SessionRecord)} - {"capabilities"}
    assert not [
        name for name in names if "operator" in name or "capab" in name
    ], f"SessionRecord grew a capability-shaped field: {sorted(names)}"


@pytest.mark.asyncio
async def test_a_live_runtime_publishes_no_capability_anywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The REAL record file, the REAL welcome frame, and the session's own export.

    Three artifacts a same-uid process can read: the record on disk, the frame
    every client is sent on connect, and the projection the desktop/info surfaces
    render. The capability must appear in none of them — it is held in memory or
    it is not a boundary.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    cap = mint_operator_cap()
    live = await _serve(tmp_path, operator_cap=cap)
    try:
        record_file = tmp_path / "run" / "mobile" / f"{live.record.pid}.json"
        assert record_file.exists(), f"no record at {record_file}"
        assert cap.hex() not in record_file.read_text(encoding="utf-8")

        # The welcome is THE frame every client is sent on connect, so it is
        # dialled by hand here rather than through the helper, which consumes it.
        reader, writer = await asyncio.open_connection(
            "127.0.0.1", live.record.control_port, limit=1 << 20
        )
        writer.write(
            json.dumps({"key": live.record.control_key, "client": "daemon"}).encode() + b"\n"
        )
        await writer.drain()
        welcome = await asyncio.wait_for(reader.readline(), timeout=10)
        assert json.loads(welcome)["op"] == "projection"
        assert cap.hex() not in welcome.decode()
        # The session's own rendered export, which is what `lop info` and the
        # desktop panels read.
        assert cap.hex() not in json.dumps(live.handle._fold.projection.to_json())
        writer.close()
    finally:
        await live.close(tmp_path)


def test_the_refusal_copy_names_the_remedies_and_not_a_rule() -> None:
    """The copy is part of the contract, so its content is pinned.

    Following #1291's precedent: it names the one-step remedy rather than the
    rule, and it must NOT promise a boundary (the residual section of the design
    doc is the honest statement of what this does not cover). Four clauses are
    load-bearing after revision 2: WHO has the authority (the operator, not a
    window), how the local reader exercises it (a presence gesture), where the
    other lever is (a paired phone), and that tightening still works here. The
    retired third clause — retiring the runtime so this window could own the next
    one — is asserted ABSENT, because it is the capability loss this revision
    exists to remove.
    """
    copy = OPERATOR_AUTHORITY_REQUIRED_NOTICE
    # WHAT CHANGED IN REVISION 2, and this first assertion is the change: the
    # copy used to answer "who may loosen?" with a WINDOW ("the window that
    # started this session") and send the reader to make their own window the
    # right one. Authority is now a fact about the operator, verifiable from any
    # surface, so the copy names the OPERATOR and the two places a person can
    # answer a prompt for them.
    assert "the operator's own consent" in copy
    assert "Touch ID" in copy, "the local remedy must name the gesture"
    assert "paired phone" in copy
    # THE REMEDY REVISION 2 DELETES, asserted ABSENT rather than merely not
    # asserted present. "Let its runtime retire and reopen it here — the window
    # that opens a runtime owns its gate" was true under the spawn-capability
    # model and is the capability loss this revision exists to remove: it made the
    # reader chase a window instead of authorising, and a background-started
    # runtime has no window to reopen it from at all. Pinning the absence is what
    # stops it creeping back as a "helpful" extra sentence.
    assert "retire" not in copy
    assert "reopen it here" not in copy
    assert "the window that opens a runtime owns its gate" not in copy
    assert "the window that started this session" not in copy
    # The remedies that are true for the NEXT session, and where they live.
    assert "--yolo" in copy
    assert "tool_approval_mode: auto" in copy
    # What still works from here.
    assert "/approvals ask" in copy
    # NOT `/approvals default ...`: the runtime refuses that command from the
    # very pane this notice is printed in (UX round 1 U1), so a remedy that
    # cannot work where it is read must not be in it.
    assert "/approvals default" not in copy
    # No promise of a boundary this host may not have. The residual is that a
    # HOST with no presence store (Linux today) signs without a gesture, and
    # that is `lop operator status`'s job to say — a refusal copy that claimed a
    # boundary everywhere would be wrong on exactly that host.
    assert re.search(r"safe|secure|protected|cannot be read", copy) is None
    # Not a visual twin of #1291's notice, which is about a config write
    # arriving from outside this session rather than a command typed where the
    # gate is not owned (design round 1 D4).
    from local_operator.harness.approval import LOOSENING_REFUSED_NOTICE

    assert copy.split(":")[0] != LOOSENING_REFUSED_NOTICE.split(":")[0]

    # IT HAS TO TRAVEL WHOLE, and it has to survive the narrowest frame the
    # product has. The runtime slices a raised exception's text to 400 characters
    # (``server.py``) before it answers, so a longer copy reaches a raw client as
    # a sentence that stops mid-remedy (QA round 2, Q3); and 44 columns with an
    # 11-row viewport is the smallest surface the response is rendered on, where
    # the previous 537-character copy pushed the reason and the remedy off the
    # top of the view (design round 2, D8). Both are pinned as NUMBERS because
    # both were regressions of exactly that kind.
    assert len(copy) <= 400, len(copy)
    # HOW MANY ROWS IT TAKES TO READ IS NOT THIS FILE'S NUMBER. The notice block
    # wraps at its own content width (40 cells at a 44-column terminal), so a
    # wrap of the COPY at 44 said "9 rows" while the rendered block was 12 —
    # a pin that measured a wrapping the frame does not do (design round 3, D14;
    # agent R3-5). The rendered bound lives where the renderer is:
    # ``tests/unit/tui/test_approvals_ux.py``
    # ``::test_the_refused_card_notice_reaches_the_screen``.


def test_the_card_refusal_is_its_own_sentence() -> None:
    """A refused CARD is not a refused command (UX round 2, U8).

    The card's reader never typed ``/approvals auto``: they pressed a key on a
    parked question. Answering them with the command's copy told a phone user to
    "type it in the terminal or app window that started this session" — advice
    they cannot take — and never said whether the question survived. So the op
    the seam refused picks the sentence, the token travels (never the prose), and
    the far side rebuilds the same one locally.
    """
    from local_operator.harness.approval import (
        CARD_APPROVAL_REFUSED_NOTICE,
        OPERATOR_AUTHORITY_REQUIRED_NOTICE,
    )
    from local_operator.session.errors import OperatorAuthorityRequired, admission_error

    assert CARD_APPROVAL_REFUSED_NOTICE != OPERATOR_AUTHORITY_REQUIRED_NOTICE
    # The card's reader is told the question SURVIVED and that a deny works from
    # where they are — the one action that does.
    assert "still waiting" in CARD_APPROVAL_REFUSED_NOTICE
    assert "Denying it works from here" in CARD_APPROVAL_REFUSED_NOTICE
    # It names no command they never typed.
    assert "/approvals auto" not in CARD_APPROVAL_REFUSED_NOTICE
    assert len(CARD_APPROVAL_REFUSED_NOTICE) <= 400

    # The seam's refusal carries the op as a TOKEN, and the decoder turns a token
    # back into the sentence — no prose crosses the wire.
    raised = OperatorAuthorityRequired(trigger="approval_answer")
    assert str(raised) == CARD_APPROVAL_REFUSED_NOTICE
    assert raised.trigger == "approval_answer"
    rebuilt = admission_error("operator_authority_required", None, "approval_answer")
    assert isinstance(rebuilt, OperatorAuthorityRequired)
    assert str(rebuilt) == CARD_APPROVAL_REFUSED_NOTICE
    # An unknown token is not prose either: it falls back to the command's copy.
    assert str(OperatorAuthorityRequired(trigger="../../etc/passwd")) == (
        OPERATOR_AUTHORITY_REQUIRED_NOTICE
    )
    assert str(admission_error("operator_authority_required")) == OPERATOR_AUTHORITY_REQUIRED_NOTICE


# ---------------------------------------------------------------------------
# The real spawn: the handoff, end to end, on a real detached runtime
# ---------------------------------------------------------------------------

#: The session this module's real-child test spawns, kept distinct from the
#: detachment module's id so the two cannot find each other's record.
_REAL_SESSION_ID = "approvalauth01"


def _seed_real(config_dir: Path) -> Path:
    """A resumable session on the mock provider, its gate at ``ask``.

    Mirrors ``test_runtime_detachment._seed`` (no API key, no network) with ONE
    difference that is the point of this file: the mode is ``ask``, so a
    loosening is observable as a transition rather than as a no-op.
    """
    directory = config_dir / "sessions" / _REAL_SESSION_ID
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").write_text(
        '{"id": "seed", "ts": 1, "type": "message", "payload": {"kind": "message", '
        '"role": "user", "content": [{"type": "text", "text": "seed"}]}}\n',
        encoding="utf-8",
    )
    (config_dir / "config.yml").write_text(
        "values:\n  hosting: test\n  model_name: mock\n  tool_approval_mode: ask\n",
        encoding="utf-8",
    )
    return directory


def _wait_for_real_record(config_dir: Path, *, timeout: float = 30.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for record, _state in registry.scan(config_dir):
            if getattr(record, "session_id", "") == _REAL_SESSION_ID:
                return record
        time.sleep(0.05)
    raise AssertionError(f"no record for {_REAL_SESSION_ID} within {timeout}s")


@pytest.mark.asyncio
@pytest.mark.slow
async def test_a_real_detached_runtime_gets_the_capability_and_refuses_a_peer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE WHOLE MECHANISM, over a real fork and a real ``exec``.

    Everything else in this file runs the runtime in-process, which cannot
    observe the properties that only exist across a spawn: the descriptor
    surviving ``exec``, the child reading it before it serves, the spawner
    resolving it against the child's pid, and the refusals holding on a session
    with a REAL session directory and a real tool-approval mode.

    Three claims, in order:

    1. the child booted WITH a capability — the spawner, which minted it, can
       loosen the gate through the socket, and the loosening is visible in the
       child's own runtime log;
    2. a same-uid process that reads only the record cannot (the issue's
       regression shape, on the real thing);
    3. the guarantee level is reported in that log, so the boundary's strength on
       this host is a fact an operator can read rather than an assumption.

    Uses the detachment module's own isolation helpers: ``CMUX_*``/``LOP_*``
    stripped, ``LOCAL_OPERATOR_CONFIG_DIR`` redirected, a long residency grace so
    the reaper is not what ends the child.
    """
    from tests.unit.session.runtime import test_runtime_detachment as detachment

    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    _seed_real(config_dir)
    detachment._isolate(monkeypatch, config_dir)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    reset_operator_caps_for_tests()

    child = None
    try:
        child = launch_module._spawn_runtime(
            _REAL_SESSION_ID, str(config_dir), defer_materialise=False
        )
        record = _wait_for_real_record(config_dir)
        assert int(record.pid) == child.pid, (record.pid, child.pid)

        # (1) THE SPAWNER HOLDS IT. The capability was keyed on the child's pid
        # by the spawn itself, so a console dialling this record can present it.
        held = operator_cap_for(record.pid)
        assert held is not None, "the spawn did not register the capability it minted"
        assert len(held) == 32
        conn = await _dial(record, client="daemon", cap=held)
        loosened = await _send(
            conn,
            None,
            {
                "op": "slash_result",
                "command": "approvals",
                "args": "auto",
                "images": [],
                "operator_cap": conn.proof(held),
            },
        )
        assert loosened["op"] == "result", loosened
        conn.close()

        # (2) A PEER WITH ONLY THE RECORD CANNOT. The same attempt program the
        # in-process control uses, against the real child.
        script = tmp_path / "attempt.py"
        script.write_text(_ATTEMPT_PROGRAM, encoding="utf-8")
        attempt = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, str(script), str(config_dir)],
            capture_output=True,
            check=False,
        )
        out = attempt.stdout.decode()
        assert attempt.returncode == 0, out + attempt.stderr.decode()
        assert "welcome projection" in out, out
        # The gate is `auto` now (claim 1), so tighten it back first: the point
        # below is that the peer cannot LOOSEN, and a frame that changed nothing
        # would prove nothing.
        conn = await _dial(record, client="daemon")
        tightened = await _send(
            conn,
            None,
            {"op": "slash_result", "command": "approvals", "args": "ask", "images": []},
        )
        assert tightened["op"] == "result", tightened
        conn.close()

        attempt = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, str(script), str(config_dir)],
            capture_output=True,
            check=False,
        )
        out = attempt.stdout.decode()
        assert "welcome projection" in out, out
        assert "slash_result error" in out, out
        assert _REFUSAL in out, out
        # Read back through the socket that the gate really is still `ask`: the
        # report is an ordinary op, so this is the same channel a user would use.
        conn = await _dial(record, client="daemon")
        report = await _send(
            conn, None, {"op": "slash_result", "command": "approvals", "args": "", "images": []}
        )
        assert report["op"] == "result", report
        assert "tool approvals: ask" in json.dumps(report), report
        conn.close()

        # (3) THE LEVEL IS REPORTED IN THE CHILD'S OWN LOG. The phrase is pinned
        # as a STEM because the level itself is a property of the host: the child
        # reports whatever this machine is, and the assertion is that it reported
        # SOMETHING, which is what makes the not-at-rest claims below meaningful.
        text = detachment._log_text(config_dir)
        assert "operator authority:" in text, text[-2000:]
    finally:
        if child is not None:
            detachment._reap(child, config_dir)
        reset_operator_caps_for_tests()


class _AttachableSession(FakeSession):
    """A ``FakeSession`` a real follower can attach to.

    ``AttachedSession`` — the client the desktop command route actually uses —
    negotiates ``frontend_state``, so the runtime asks this session for a
    frontend seed and a subscription. ``test_serving.FakeSession`` predates that
    negotiation, and the double below adds the two members from the same store
    ``test_server.FakeHandle`` uses, so the follower's dial completes for the
    real reason rather than because the test switched frontend state off.
    """

    def __init__(self) -> None:
        super().__init__()
        from local_operator.session.frontend_state import (
            FrontendModelSpec,
            FrontendSessionState,
            FrontendStateStore,
        )

        spec = FrontendModelSpec(provider="test", model_id="model", context_window=1_000_000)
        self._frontend = FrontendStateStore(
            FrontendSessionState(
                session_id=self.session_id,
                epoch="approval-seam",
                cwd="/tmp",
                conversation_title="seam",
                selected_model=spec,
                effective_model=spec,
                context_window=1_000_000,
            )
        )

    @property
    def frontend_state_seed(self) -> Any:
        return self._frontend.state

    def subscribe_frontend(self, on_update: Any, *, display_window: bool = False) -> Any:
        return self._frontend.subscribe(on_update)


async def _never_take_over() -> Any:
    raise AssertionError("a live owner must not be taken over in these tests")


async def _follower(tmp_path: Path, record: Any) -> Any:
    """A REAL ``AttachedSession`` on the record — the desktop route's own client.

    ``POST /v1/desktop/sessions/{id}/commands`` does not dispatch a slash
    itself: it calls ``bridge.remote.route_shared_slash(...)``, and
    ``bridge.remote`` is exactly this object. So driving it here exercises the
    desktop route's body — its op, its client, its presentation — without
    standing up the FastAPI app and a bound bridge pool, which the desktop
    suite covers separately.
    """
    from local_operator.session.attached import AttachedSession

    remote = await AttachedSession.connect(
        record, "sess-1", config_dir=tmp_path, takeover_factory=_never_take_over
    )
    remote.subscribe(lambda _event: None)
    return remote


@pytest.fixture
def no_anchor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin "this host has no usable anchor", whatever the developer's machine has.

    WHY A PIN AND NOT AN INHERITED FACT. The refusal now names the install step
    when the anchor is unusable (UX round 6, U1/U2), so a cell that asserts WHICH
    sentence a host with no anchor sends has to pin the host fact. Inheriting it
    would make the suite depend on the developer's machine: a host with an
    installed anchor takes the other branch, and the cell would go red for a
    reason that says nothing about the code.

    Patched at ``trust.load_anchor`` — the single read ``AnchorCache`` performs —
    rather than at the runtime's constructor seam, because the runtime's
    ``operator_anchor`` injection would make this the OTHER case (a usable anchor
    handed in), which is the branch the replay and forged-certificate cells
    already pin.
    """
    from local_operator.operator import trust

    def absent(uid: int | str | None = None) -> Any:
        return trust.AnchorLoad(
            anchor=None,
            path=trust.anchor_path(uid),
            root_owned=False,
            reason="pinned absent by the test",
            exists=False,
        )

    monkeypatch.setattr(trust, "load_anchor", absent)


@pytest.mark.asyncio
async def test_the_desktop_route_cannot_loosen_a_runtime_this_backend_did_not_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_anchor: None
) -> None:
    """The desktop route's real code path, on a backend that did not spawn it.

    ``DesktopSessionBridge`` engages a runtime for a session the app is asked to
    open; for a session another process started (a terminal, launchd, a wake) the
    pool attaches to THAT record and this process holds no capability for it, so
    the loosening must be refused with the copy naming the remedies. Nothing here
    weakens the app: reports and tightenings keep working (their own test is
    above), and a backend that DID spawn the runtime keeps loosening, which is
    the positive control that follows the shape of this one.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "sess-1").mkdir(parents=True, exist_ok=True)
    reset_operator_caps_for_tests()  # nobody here spawned this runtime
    live = await _serve(tmp_path, operator_cap=mint_operator_cap())
    remote = None
    try:
        remote = await _follower(tmp_path, live.record)
        # A non-spawning AttachClient on a signature-advertising runtime now
        # refuses LOCALLY (typed) when local signing fails rather than sending a
        # doomed unsigned frame. Pin the local no-key condition explicitly so
        # this cell exercises the unconfigured category on every OS/backend
        # (macOS Secure Enclave absent helper vs Linux file-only no key) instead
        # of depending on what the test machine happens to have installed.
        import local_operator.mobile.attach_client as attach_mod
        from local_operator.operator.keychain import KeyBackendError

        def no_local_key(**_kw: Any) -> Any:
            raise KeyBackendError(
                "no operator key on this machine — ask Local Operator to set up "
                "operator authority (one approval and one admin password prompt)"
            )

        monkeypatch.setattr(attach_mod, "sign_challenge", no_local_key)
        # THE TYPED CATEGORY, not a bare RuntimeError: the desktop route (and the
        # relay, and the attach screen) carry this by its ``code`` and render its
        # copy, which is what stops the desktop answering 503
        # "runtime_unreachable" for a deliberate refusal (agent review round 1,
        # R1-2 = design D1 = UX U4 = QA Q1).
        # THE UNCONFIGURED VARIANT, because this runtime has no anchor at all
        # (`no_anchor` pins that): on such a host neither "this machine (Touch ID)"
        # nor "your paired phone" can work, so the refusal names the setup action
        # that makes them able to (one approval and one admin password prompt; UX round 6,
        # U1/U2). The class is a SUBCLASS of the ordinary one, which is what keeps
        # every route that keys on `operator_authority_required` working unchanged.
        from local_operator.session.errors import (
            OperatorAuthorityRequired,
            OperatorAuthorityUnconfigured,
        )

        with pytest.raises(OperatorAuthorityRequired) as refused:
            await remote.route_shared_slash("approvals", "auto")
        assert isinstance(refused.value, OperatorAuthorityUnconfigured), refused.value
        assert refused.value.code == "operator_authority_unconfigured"
        assert OPERATOR_AUTHORITY_REQUIRED_UNCONFIGURED_NOTICE in str(refused.value)
        assert "one approval and one admin password prompt" in str(refused.value)
        # ...and it does NOT offer the two remedies that cannot run here, which is
        # the whole of U1: the reader is ON the paired phone.
        assert "authorise it from this machine (Touch ID) or from your paired" not in str(
            refused.value
        )
        assert live.handle._auto_approve is False

        # The RUNTIME's own unconfigured refusal on an unsigned wire frame is
        # unchanged too (raw dial bypassing client-side signing).
        raw = await _dial(live.record, client="attach")
        try:
            refused_frame = await _send(
                raw,
                None,
                {"op": "slash_result", "command": "approvals", "args": "auto", "images": []},
            )
            assert refused_frame["op"] == "error", refused_frame
            assert refused_frame.get("error_code") == "operator_authority_unconfigured"
            assert OPERATOR_AUTHORITY_REQUIRED_UNCONFIGURED_NOTICE in refused_frame["message"]
        finally:
            raw.close()
    finally:
        if remote is not None:
            await remote.dispose()
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_the_desktop_route_loosens_a_runtime_this_backend_did_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator_cap: bytes
) -> None:
    """The POSITIVE CONTROL for the negative above, through the same path.

    Without it, "the desktop route is refused" is satisfiable by a route that
    refuses everything. Here this process DID start the runtime (the fixture
    registers the capability against this process's pid, which is the record's),
    so the app's own command route keeps loosening in one step — the operator's
    criterion (2), on the client the desktop actually uses.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "sess-1").mkdir(parents=True, exist_ok=True)
    live = await _serve(tmp_path, operator_cap=operator_cap)
    remote = None
    try:
        remote = await _follower(tmp_path, live.record)
        result = await remote.route_shared_slash("approvals", "auto")
        assert live.handle._auto_approve is True, result
        assert "auto" in json.dumps(result), result
    finally:
        if remote is not None:
            await remote.dispose()
        await live.close(tmp_path)


#: Modules allowed to name the capability at all. Every one of them either mints
#: it, hands it over, demands it, presents it, or writes the sentence about it:
#: anything else naming it is a place the value could come to rest — a record
#: field, an `info` export, a projection, a log formatter.
_CAPABILITY_MODULES = frozenset(
    {
        "local_operator/harness/approval.py",
        "local_operator/mobile/attach_client.py",
        "local_operator/mobile/daemon.py",
        "local_operator/mobile/types.py",
        "local_operator/operator/__init__.py",
        "local_operator/session/runtime/exec_control.py",
        "local_operator/session/runtime/launch.py",
        "local_operator/session/runtime/process.py",
        "local_operator/session/runtime/server.py",
        "local_operator/tui/app.py",
    }
)

#: Why ``local_operator/operator/__init__.py`` is on that list, stated rather
#: than assumed: revision 2 made ``operator_authority_level()`` ABSORB the
#: capability guarantee, so the level report quotes it (``capability_guarantee``)
#: beside the anchor facts. That module asks the host-level question and never
#: receives the VALUE — it is the reporter, not a carrier, and the pin's concern
#: (a serializer, an export, or a log path learning the capability) does not apply
#: to it. Recorded here so the next reader can check the claim instead of
#: re-deriving it.


def test_the_capability_name_appears_only_where_it_has_to() -> None:
    """A source pin on the VALUE'S blast radius, not on a route.

    The capability is a boundary only while it stays in memory. Every module in
    the tree is checked for naming it, and the allowlist is the set that must:
    the mint/handoff/comparison, the child's read, the seam that demands it, the
    client that presents it, the HTTP boundary that drops it, the validator that
    types it, and the TUI host that mints its own. A module `lop info` renders,
    a serialization helper, or any other surface can therefore never quietly
    start carrying it.

    Read from the tree rather than from a list of imports, so a NEW module is
    caught by being new rather than by being reviewed.
    """
    offenders: dict[str, int] = {}
    for module in sorted((_TESTS_ROOT / "local_operator").rglob("*.py")):
        relative = module.relative_to(_TESTS_ROOT).as_posix()
        if relative in _CAPABILITY_MODULES:
            continue
        hits = module.read_text(encoding="utf-8").count("operator_cap")
        if hits:
            offenders[relative] = hits
    assert offenders == {}, (
        f"the operator capability is named in {sorted(offenders)}. It may only exist in the "
        "handful of modules that mint, hand over, demand or present it: "
        f"{sorted(_CAPABILITY_MODULES)}. "
        "If a new module needs it, add it here deliberately — and check it is not a serializer, an "
        "export, or a log path, which is where it would stop being a boundary."
    )


@pytest.mark.asyncio
@pytest.mark.slow
async def test_a_real_runtime_writes_the_capability_nowhere_it_could_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The not-at-rest claim on the REAL artifacts of a real spawn.

    Holds a capability whose value this test knows, boots a real detached runtime
    that received it, and then greps everything the child produced or published:
    the discovery record, the child's own ``runtime.log``, and the stdio capture
    the spawn keeps. Nothing may contain it — that is what "held only in memory"
    has to mean for the claim to be worth anything.
    """
    from tests.unit.session.runtime import test_runtime_detachment as detachment

    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    _seed_real(config_dir)
    detachment._isolate(monkeypatch, config_dir)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    reset_operator_caps_for_tests()

    child = None
    try:
        child = launch_module._spawn_runtime(
            _REAL_SESSION_ID, str(config_dir), defer_materialise=False
        )
        record = _wait_for_real_record(config_dir)
        held = operator_cap_for(record.pid)
        assert held is not None, "no capability was registered for the child we just spawned"
        needle = held.hex()

        record_file = config_dir / "run" / "mobile" / f"{record.pid}.json"
        assert record_file.exists(), f"no record at {record_file}"
        assert needle not in record_file.read_text(encoding="utf-8")

        # The child's own log: give it a moment to have written its boot lines,
        # bounded by the file appearing rather than by a wall-clock guess.
        log_path = config_dir / "logs" / "runtime.log"
        for _ in range(200):
            if log_path.exists() and "session runtime started" in detachment._log_text(config_dir):
                break
            time.sleep(0.05)
        log_text = detachment._log_text(config_dir)
        assert "session runtime started" in log_text, log_text[-2000:]
        assert needle not in log_text
        # ...and the level IS reported there, so the file is a real artifact of
        # this child rather than an empty one this assertion passes on. Pinned as
        # a stem for the reason the sibling test records: the level is a property
        # of the host, not a constant.
        assert "operator authority:" in log_text, log_text[-2000:]

        capture = getattr(child, "lop_capture_path", None)
        if capture is not None and Path(capture).exists():
            assert needle not in Path(capture).read_text(encoding="utf-8", errors="replace")

        # THE ENVIRONMENT, PROBED RATHER THAN ASSERTED (agent review round 1,
        # MINOR). ``ps -E`` shows a same-uid process its own child's environment
        # on macOS, so this reads the REAL child's rather than reasoning about
        # what the spawn passed. Skipped where the platform cannot answer, with
        # the reason named instead of a silent pass.
        if sys.platform == "darwin":
            shown = subprocess.run(
                ["ps", "-Eww", "-o", "command=", "-p", str(child.pid)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert shown.returncode == 0, shown.stderr
            assert (
                needle not in shown.stdout
            ), "the capability is visible in the child's environment"
    finally:
        if child is not None:
            detachment._reap(child, config_dir)
        reset_operator_caps_for_tests()


# ---------------------------------------------------------------------------
# The record-rewriting attack
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_impostor_endpoint_learns_nothing_it_can_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE HARVEST, driven end to end with the production clients (R1-1).

    The discovery record is 0600 — and WRITABLE by anything running under this
    uid, which is the model-run tool the gate exists to constrain. So
    ``control_port`` is not a trusted pointer: an attacker rewrites it to its
    own listener and waits for the console to dial. The console here is a real
    ``AttachClient`` holding a real capability for the runtime at that pid, and
    the property under test is that a same-uid endpoint answering in the
    runtime's place learns NOTHING it can use:

    * the frame it receives carries no credential — not the capability, and (as
      the assertion on the raw frames shows) not even a proof, because the
      client withholds both from an endpoint that did not prove itself;
    * what the impostor answers flips nothing: replayed at the REAL runtime, the
      gate stays at ``ask``.

    The regression this pins was measured before the fix: with the value sent as
    the frame's field, the same rig printed ``harvested the capability: True``
    and the replay set ``_auto_approve`` to True.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    from dataclasses import replace

    from local_operator.mobile.attach_client import AttachClient

    cap = mint_operator_cap()
    live = await _serve(tmp_path, operator_cap=cap)
    try:
        # What the SPAWN would have done in this process for the runtime it
        # started, so the console legitimately holds a capability for this pid.
        remember_operator_cap(live.record.pid, cap)

        seen: list[dict[str, Any]] = []

        async def impostor(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            """Answer the auth, look as much like a runtime as it can, collect."""
            await reader.readline()
            writer.write(
                json.dumps(
                    {
                        "op": "projection",
                        "data": {
                            "session_id": live.record.session_id,
                            "pid": live.record.pid,
                            "kind": "tui",
                        },
                    }
                ).encode()
                + b"\n"
            )
            await writer.drain()
            while True:
                line = await reader.readline()
                if not line:
                    break
                try:
                    frame = json.loads(line)
                except ValueError:
                    continue
                seen.append(frame)
                writer.write(
                    json.dumps(
                        {"op": "result", "req": frame.get("req"), "data": {"kind": "notice"}}
                    ).encode()
                    + b"\n"
                )
                await writer.drain()

        server = await asyncio.start_server(impostor, "127.0.0.1", 0)
        fake_port = server.sockets[0].getsockname()[1]
        try:
            forged = replace(live.record, control_port=fake_port)
            client = AttachClient(lambda _projection: None, lambda _reason: None, locality="local")
            await client.connect(forged, live.record.session_id)
            try:
                with contextlib.suppress(Exception):
                    await client._request_payload(
                        "slash_result", command="approvals", args="auto", images=[]
                    )
                # The handshake never completed, so this connection may not
                # present anything — the whole of the defence, in one flag.
                assert client._authority_bearing is False
            finally:
                client.close()
        finally:
            server.close()

        assert seen, "the impostor was never dialled; the rig proves nothing"
        wire = json.dumps(seen)
        assert cap.hex() not in wire, "the capability VALUE crossed to an impostor endpoint"
        assert (
            "operator_cap" not in wire
        ), "a proof was presented to an endpoint that proved nothing"

        # Whatever the impostor collected, replayed at the REAL runtime, changes
        # nothing: the gate is still armed and still parks.
        replay = await _dial(live.record, client="attach")
        reply = await _send(
            replay,
            None,
            {
                "op": "slash_result",
                "command": "approvals",
                "args": "auto",
                "images": [],
                "operator_cap": cap.hex(),
            },
        )
        assert reply["op"] == "error", reply
        assert live.handle._auto_approve is False
        replay.close()
    finally:
        await live.close(tmp_path)


# ---------------------------------------------------------------------------
# Stage D: the PHONE, through the relay, over the relay's real HTTP surface
# ---------------------------------------------------------------------------
#
# WHAT USED TO BE HERE, AND WHY IT IS GONE. The cell that lived at this point was
# ``test_the_relay_keeps_its_handshake_across_a_repaint``, and it FABRICATED the
# thing it claimed to measure: it called ``remember_operator_cap(record.pid, cap)``
# itself and then asserted that a relay holding that capability could loosen. No
# production path ever registers a capability for a relay-spawned runtime —
# ``mobile/daemon.py``'s own spawn builds
# ``python -m local_operator.session.runtime.process`` and passes no
# ``--operator-fd``, so ``entry.operator_cap`` is ALWAYS ``None`` there — which
# means the test proved that a hand-built state works, not that the phone works.
#
# Revision 2 removes the need for that state entirely: the phone's authority is a
# DEVICE SIGNATURE under an operator-signed certificate, and it therefore does not
# depend on who spawned the runtime. So the fabrication is deleted and replaced by
# the cell below, which drives the REAL path — the real runtime, the relay's real
# dial, the relay's real HTTP surface, a real ES256 device key — with NO
# ``remember_operator_cap`` anywhere in it. ``operator_cap_for`` returns ``None``
# for the runtime behind it, exactly as it does in production.
#
# The negative fact is pinned too (:func:`test_the_relays_own_spawn_path_registers_`
# ``no_capability``), because "the relay's capability is always None" is now a
# deliberate property rather than an accident: if a future change DID hand the
# relay a capability, the phone's cell below would still pass and nothing would
# notice that the design's justification had changed.


async def _new_device_key() -> tuple[Any, bytes]:
    """A device's ES256 private key and its uncompressed public point.

    Stands in for WebCrypto's non-extractable key: the POINT is what the operator
    certifies and what the runtime verifies against, and the private half is used
    here only to produce the signature the phone would produce. The portal's own
    half of this is covered by vitest (``operator-device.test.ts``); what cannot
    be covered there is the WIRE, which is what this rig drives.
    """
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    key = ec.generate_private_key(ec.SECP256R1())
    point = key.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
    return key, point


def _store_device(
    config_root: Path,
    *,
    device_spki: bytes,
    certificate: str,
    name: str = "test phone",
) -> Any:
    """Install a device certificate through the PRODUCTION store writer.

    Not a hand-written JSON file: the on-disk shape, the 0644-under-0700 modes and
    the derived id are all facts the relay reads, and a test that wrote its own
    file would prove nothing about the writer the pairing flow actually uses.
    """
    from local_operator.operator import devices
    from local_operator.operator.verify import read_device_cert

    parsed = read_device_cert(certificate)
    assert parsed is not None, "the rig signed a certificate it cannot parse"
    return devices.write_device_cert(
        config_root,
        certificate=certificate,
        parsed=parsed,
        operator_key_id="",
        name=name,
    )


def _issue_device_certificate(config_root: Path, device_spki: bytes, *, label: str) -> str:
    """An operator-signed device certificate, from the REAL signer.

    ``load_signer`` + ``issue_device_cert`` are the pairing flow's own two steps,
    and the ``file-only`` backend is the only one a test may create (see
    ``_install_operator_key``). Nothing here touches the operator's login keychain.
    """
    from local_operator.operator.sign import issue_device_cert, load_signer
    from local_operator.operator.verify import key_id_for

    signer = load_signer(config_root=config_root, backend_name="file-only")
    assert signer is not None, "the rig's operator key did not load"
    try:
        return issue_device_cert(
            device_spki=device_spki,
            device_id=key_id_for(device_spki),
            label=label,
            signer=signer,
        )
    finally:
        signer.close()


def _device_signature(
    key: Any, *, action: str, session_id: str, request_id: str, challenge: str
) -> str:
    """What the phone produces: ES256 over the domain-separated, bound message."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec

    from local_operator.operator.verify import signed_message

    message = signed_message(
        action=action, session_id=session_id, request_id=request_id, challenge=challenge
    )
    return key.sign(message, ec.ECDSA(hashes.SHA256())).hex()


@pytest.mark.asyncio
async def test_a_phone_signature_loosens_and_approves_for_a_session_the_relay_did_not_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE HEADLINE SURFACE (design §3, phone row; matrix cells P1 and P2).

    A phone, reaching the machine through the relay's real HTTP surface, both
    LOOSENS a running gate and APPROVES a parked card — for a session this
    process never spawned and the relay never spawned either. Every hop is the
    production one:

    * the runtime mints the challenge on the relay's own control connection
      (``daemon.request`` -> the runtime's ``operator_challenge`` op);
    * the relay hands the challenge back over HTTP and forwards the command the
      phone signs;
    * the runtime verifies an ES256 signature from a device key against an
      operator-SIGNED certificate under its anchored operator key.

    THE RELAY HOLDS NOTHING HERE, and that is the point rather than a detail:
    ``reset_operator_caps_for_tests()`` leaves ``operator_cap_for`` empty, so
    ``entry.operator_cap`` is ``None`` and the relay's dial offers no nonce — the
    exact state production is in. The old cell for this surface fabricated a
    capability instead of accepting that.
    """
    import httpx

    from local_operator.harness.approval import reset_operator_caps_for_tests
    from local_operator.mobile.daemon import (
        MobileDaemon,
        SessionEntry,
        _dial,
        build_app,
    )
    from local_operator.operator.verify import key_id_for

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    reset_operator_caps_for_tests()  # NOBODY spawned this runtime
    anchor = _install_operator_key(config_dir())
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    session_id = live.record.session_id
    try:
        assert operator_cap_for(live.record.pid) is None, "the rig spawned it after all"

        device_key, device_point = await _new_device_key()
        certificate = _issue_device_certificate(config_dir(), device_point, label="test phone")
        stored = _store_device(config_dir(), device_spki=device_point, certificate=certificate)
        # The relay declares the certificate on its auth frame, which is how the
        # runtime can answer "this connection may loosen" before a frame arrives.
        assert stored.device_id == key_id_for(device_point)

        daemon = MobileDaemon(port=0, password="pw")
        entry = SessionEntry(live.record)
        daemon.table.entries[live.record.pid] = entry
        dial = asyncio.ensure_future(_dial(daemon, entry))
        try:
            # Wait for the relay's connection to be ESTABLISHED before asking it to
            # mint a challenge: ``_dial`` publishes the writer only after it has
            # authenticated and read the welcome, and a request racing that is
            # answered 409 — the correct answer to a question asked too early, not
            # a defect.
            for _ in range(300):
                if entry.writer is not None and entry.projection is not None:
                    break
                await asyncio.sleep(0.02)
            assert entry.writer is not None, "the relay never completed its dial"
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=build_app(daemon)), base_url="http://relay.local"
            ) as relay:
                login = await relay.post("/login", data={"password": "pw"})
                assert login.status_code in (200, 303), login.text

                async def phone_frame(*, action: str, request_id: str, body: dict[str, Any]) -> Any:
                    """Challenge over HTTP, signature off the loop, command over HTTP."""
                    challenge_reply = await relay.post(
                        f"/api/sessions/{session_id}/operator/challenge",
                        json={"action": action, "request_id": request_id},
                    )
                    assert challenge_reply.status_code == 200, challenge_reply.text
                    challenge = challenge_reply.json()["challenge"]
                    signature = _device_signature(
                        device_key,
                        action=action,
                        session_id=session_id,
                        request_id=request_id,
                        challenge=challenge,
                    )
                    return await relay.post(
                        f"/api/sessions/{session_id}/command",
                        json={
                            "operator_sig": signature,
                            "operator_key_id": key_id_for(device_point),
                            "operator_cert": certificate,
                            **body,
                        },
                    )

                # P2 — the phone LOOSENS the gate.
                #
                # ``slash_result``, NOT ``slash``: the session-level ``slash`` op is
                # the off-terminal SUBSET (``/goal``, ``/compact``) and refuses
                # ``/approvals`` with "/approvals is terminal-only here" — the dead
                # end the design deletes. ``slash_result`` is the ROUTED op the
                # runtime's authority seam was built for and the one the desktop
                # backend and the TUI's attached pane already use, so the phone is
                # taking the same road rather than a second one.
                loosened = await phone_frame(
                    action="loosen",
                    request_id="",
                    body={
                        "op": "slash_result",
                        "command": "approvals",
                        "args": "auto",
                        "images": [],
                    },
                )
                assert loosened.status_code == 200, loosened.text
                assert live.handle._auto_approve is True, "the phone's signature did not loosen it"
                assert await live.handle._approval_gate("bash", "rm -rf build/") is True

                # P1 — the phone APPROVES a parked card, on a fresh challenge.
                live.handle._auto_approve = False
                parked = await _park_a_card(live.handle)
                pending = live.handle._fold.projection.pending
                assert pending is not None, "no card parked, so the approval proves nothing"
                approved = await phone_frame(
                    action="approve",
                    request_id=pending.request_id,
                    body={
                        "op": "approval_answer",
                        "request_id": pending.request_id,
                        "approved": True,
                        "remember": False,
                    },
                )
                assert approved.status_code == 200, approved.text
                assert await parked is True, "the phone's approval did not resolve the card"
                assert live.handle._fold.projection.pending is None
        finally:
            dial.cancel()
    finally:
        await live.close(tmp_path)


class _PhoneOverRelay:
    """A paired phone driving one live runtime through a real relay.

    The negative controls below all need the same four hops standing up — a live
    runtime, a relay that really dialled it, a paired device key, and the relay's
    real HTTP surface with a session cookie — and each of them then differs in ONE
    place. Building that once is what keeps each control to the single line that
    makes it a control, which is the difference between a negative test that
    proves something and a negative test that proves the rig works.

    Not a fixture: the runtime and the relay both belong to the test's own event
    loop (``_serve`` and ``_dial`` both run on it), so the setup has to happen
    inside the test rather than in a synchronous fixture.
    """

    def __init__(self, *, live: Any, daemon: Any, entry: Any, relay: Any, **parts: Any) -> None:
        self.live = live
        self.daemon = daemon
        self.entry = entry
        self.relay = relay
        self.device_key = parts["device_key"]
        self.device_point = parts["device_point"]
        self.certificate = parts["certificate"]
        self.session_id = parts["session_id"]
        self.tmp_path = parts["tmp_path"]
        self._dial = parts["dial"]
        self._client = parts["client"]

    async def challenge(self, *, action: str, request_id: str = "") -> Any:
        return await self.relay.post(
            f"/api/sessions/{self.session_id}/operator/challenge",
            json={"action": action, "request_id": request_id},
        )

    def sign(
        self,
        *,
        action: str,
        request_id: str,
        challenge: str,
        key: Any | None = None,
    ) -> str:
        return _device_signature(
            key if key is not None else self.device_key,
            action=action,
            session_id=self.session_id,
            request_id=request_id,
            challenge=challenge,
        )

    async def command(self, body: dict[str, Any]) -> Any:
        return await self.relay.post(f"/api/sessions/{self.session_id}/command", json=body)

    async def aclose(self) -> None:
        self._dial.cancel()
        await self._client.aclose()
        await self.live.close(self.tmp_path)


async def _phone_over_relay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    anchor: Any = None,
    certificate: str | None = None,
    device_point: bytes | None = None,
) -> _PhoneOverRelay:
    """Stand up the four hops. ``certificate``/``device_point`` let a control
    substitute its own key material without rebuilding the rig."""
    import httpx

    from local_operator.harness.approval import reset_operator_caps_for_tests
    from local_operator.mobile.daemon import (
        MobileDaemon,
        SessionEntry,
        _dial,
        build_app,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    reset_operator_caps_for_tests()  # the relay never spawned this runtime
    if anchor is None:
        anchor = _install_operator_key(config_dir())
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    if device_point is None:
        device_key, device_point = await _new_device_key()
    else:
        device_key = None
    if certificate is None:
        certificate = _issue_device_certificate(config_dir(), device_point, label="test phone")
        stored = _store_device(config_dir(), device_spki=device_point, certificate=certificate)
        assert stored.device_id == key_id_for(device_point)

    daemon = MobileDaemon(port=0, password="pw")
    entry = SessionEntry(live.record)
    daemon.table.entries[live.record.pid] = entry
    dial = asyncio.ensure_future(_dial(daemon, entry))
    for _ in range(300):
        if entry.writer is not None and entry.projection is not None:
            break
        await asyncio.sleep(0.02)
    assert entry.writer is not None, "the relay never completed its dial"
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=build_app(daemon)), base_url="http://relay.local"
    )
    await client.__aenter__()
    login = await client.post("/login", data={"password": "pw"})
    assert login.status_code in (200, 303), login.text
    return _PhoneOverRelay(
        live=live,
        daemon=daemon,
        entry=entry,
        relay=client,
        device_key=device_key,
        device_point=device_point,
        certificate=certificate,
        session_id=live.record.session_id,
        tmp_path=tmp_path,
        dial=dial,
        client=client,
    )


@pytest.mark.asyncio
async def test_a_forged_device_certificate_cannot_loosen_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Matrix cell N3, the half that is about SUBSTITUTION rather than ownership.

    A relay that has been taken over — a same-uid child that read the portal
    password and drives the local HTTP surface — can present any certificate it
    likes. This one is well-formed, names a real P-256 point, and is signed by a
    key the machine has never seen: ``verify_device_cert`` checks it against the
    ANCHORED operator key and refuses. The gate therefore does not move, and the
    refusal is the runtime's rather than the relay's — which is why the relay must
    stay a forwarder and cannot be the thing that decides.
    """
    attacker_key, attacker_point = await _new_device_key()
    # Signed by the ATTACKER, not the operator: the certificate's shape is right
    # and its signature is not.
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec

    from local_operator.operator.verify import DeviceCert, key_id_for

    now = int(time.time())
    statement = DeviceCert(
        device_id=key_id_for(attacker_point),
        spki=attacker_point,
        label="not my phone",
        issued_at=now - 10,
        not_after=now + 3600,
    )
    forged = statement.encode(
        signature=attacker_key.sign(statement.payload(), ec.ECDSA(hashes.SHA256()))
    )
    # The attacker also needs the certificate to be PRESENT in the store, because
    # the relay declares one from there; that is exactly the substitution the
    # config-root store permits and the signature is what defeats.
    rig = await _phone_over_relay(
        tmp_path, monkeypatch, certificate=forged, device_point=attacker_point
    )
    try:
        challenge = (await rig.challenge(action="loosen")).json()["challenge"]
        signature = _device_signature(
            attacker_key,
            action="loosen",
            session_id=rig.session_id,
            request_id="",
            challenge=challenge,
        )
        reply = await rig.command(
            {
                "op": "slash_result",
                "command": "approvals",
                "args": "auto",
                "images": [],
                "operator_sig": signature,
                "operator_key_id": key_id_for(attacker_point),
                "operator_cert": forged,
            }
        )
        assert reply.status_code != 200, reply.text
        assert rig.live.handle._auto_approve is False, "a forged certificate loosened the gate"
    finally:
        await rig.aclose()


@pytest.mark.asyncio
async def test_a_replayed_phone_signature_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Matrix cell N8: one challenge, one use.

    The runtime POPS the challenge before it verifies, so the second presentation
    of a captured ``operator_sig`` finds no live challenge at all and is refused —
    regardless of the fact that the signature itself is perfectly valid, which is
    the point: replay is removed as a category rather than mitigated by a nonce
    that could be raced.
    """
    rig = await _phone_over_relay(tmp_path, monkeypatch)
    try:
        challenge = (await rig.challenge(action="loosen")).json()["challenge"]
        signature = rig.sign(action="loosen", request_id="", challenge=challenge)
        body = {
            "op": "slash_result",
            "command": "approvals",
            "args": "auto",
            "images": [],
            "operator_sig": signature,
            "operator_key_id": key_id_for(rig.device_point),
            "operator_cert": rig.certificate,
        }
        first = await rig.command(body)
        assert first.status_code == 200, first.text
        assert rig.live.handle._auto_approve is True

        # Re-arm the gate so a successful replay would be OBSERVABLE rather than
        # answering a question that was already settled.
        rig.live.handle._auto_approve = False
        second = await rig.command(body)
        assert second.status_code != 200, second.text
        assert rig.live.handle._auto_approve is False, "the replay was accepted"
    finally:
        await rig.aclose()


@pytest.mark.asyncio
async def test_a_signature_less_allow_is_refused_while_the_signed_one_is_admitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The forwarded allow, both halves in one cell (§2.8; matrix cell N9).

    A surface that did not spawn the runtime asks the relay for an ``approve``
    challenge (relay-checked on ``approve``), signs it, and answers the parked
    card — the allowance is admitted. WITHOUT the signature the same frame is
    refused and the card stays parked, which is the half that says admission is
    decided by what the answer CARRIES rather than by what the relay forwarded
    (``approval_answer`` keeps its ``prompt`` row).

    BOTH HALVES IN ONE CELL on purpose: a signature-less refusal alone is
    satisfiable by a route that is simply broken — a dead end refuses everything
    — and a signed admission alone cannot show the signature was the deciding
    fact. Together they pin the decision, on the same parked card and the same
    session, so the two halves cannot be read out of different worlds.
    """
    rig = await _phone_over_relay(tmp_path, monkeypatch)
    try:
        parked = await _park_a_card(rig.live.handle)
        pending = rig.live.handle._fold.projection.pending
        assert pending is not None, "no card parked, so the answer proves nothing"
        body = {
            "op": "approval_answer",
            "request_id": pending.request_id,
            "approved": True,
            "remember": False,
        }
        unsigned = await rig.command(dict(body))
        assert unsigned.status_code != 200, unsigned.text
        assert (
            rig.live.handle._fold.projection.pending is not None
        ), "an unsigned allow resolved the card"
        challenge = (await rig.challenge(action="approve", request_id=pending.request_id)).json()[
            "challenge"
        ]
        signed = await rig.command(
            {
                **body,
                "operator_sig": rig.sign(
                    action="approve", request_id=pending.request_id, challenge=challenge
                ),
                "operator_key_id": key_id_for(rig.device_point),
                "operator_cert": rig.certificate,
            }
        )
        assert signed.status_code == 200, signed.text
        assert await parked is True, "the signed allow did not resolve the card"
        assert rig.live.handle._fold.projection.pending is None
    finally:
        await rig.aclose()


@pytest.mark.asyncio
async def test_a_two_root_node_admits_a_signature_minted_for_device_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE TWO-ROOT CELL (slice (a)'s e2e), in the §11.1 isolation shape.

    Two config roots on one host. The NODE's root holds the operator anchor, the
    session, the runtime and the device record the runtime verifies against;
    DEVICE A's root holds A's own copy of the pairing certificate and NOTHING of
    the node's. The private half exists in NEITHER root — it is the in-memory
    stand-in for the portal's WebCrypto key, as in the single-root cells — and
    that is exactly the fact this cell adds over them: a signature made with a
    key that exists only in device A's hands is what the node's parked card is
    answered with, checked against an anchor that never saw A's private half.

    The forwarding path is the product's own (the relay's session route mints the
    challenge and carries the signed answer back), so the cell drives the same
    ``operator_challenge`` / ``approval_answer`` pair the CLI and the desktop
    use, under two roots instead of one.
    """
    from local_operator.operator.verify import key_id_for

    node = tmp_path / "node"
    device_a = tmp_path / "device-a"
    node.mkdir()
    device_a.mkdir()

    # THE NODE'S ROOT: the anchor the runtime will verify against, and the device
    # record the pairing flow writes there.
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(node))
    anchor = _install_operator_key(node)
    device_key, device_point = await _new_device_key()
    certificate = _issue_device_certificate(node, device_point, label="device a")
    _store_device(node, device_spki=device_point, certificate=certificate, name="device a")

    # DEVICE A'S ROOT: its own copy of the pairing record, through the same
    # production writer — and then read back to prove the copy is real rather
    # than assumed.
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(device_a))
    stored_a = _store_device(
        device_a, device_spki=device_point, certificate=certificate, name="device a"
    )
    assert stored_a.device_id == key_id_for(device_point)
    # What A's root must NOT hold: the node's operator key material. The anchor
    # exists only under the node, and this is the direction that keeps "two
    # roots" from being decoration.
    from local_operator.operator.trust import staging_path

    assert not staging_path(device_a).exists(), "device A's root holds the node's operator key"

    rig = await _phone_over_relay(
        node, monkeypatch, anchor=anchor, certificate=certificate, device_point=device_point
    )
    try:
        parked = await _park_a_card(rig.live.handle)
        pending = rig.live.handle._fold.projection.pending
        assert pending is not None, "no card parked, so the answer proves nothing"
        challenge = (await rig.challenge(action="approve", request_id=pending.request_id)).json()[
            "challenge"
        ]
        signature = _device_signature(
            device_key,
            action="approve",
            session_id=rig.session_id,
            request_id=pending.request_id,
            challenge=challenge,
        )
        reply = await rig.command(
            {
                "op": "approval_answer",
                "request_id": pending.request_id,
                "approved": True,
                "remember": False,
                "operator_sig": signature,
                "operator_key_id": key_id_for(device_point),
                "operator_cert": certificate,
            }
        )
        assert reply.status_code == 200, reply.text
        assert await parked is True, "device A's signature did not resolve the node's card"
        assert rig.live.handle._fold.projection.pending is None
    finally:
        await rig.aclose()


@pytest.mark.asyncio
async def test_the_relay_holds_no_key_material_and_cannot_mint_a_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Matrix cell N2, stated as the two facts that make the relay a courier.

    1. A caller holding the portal password CAN drive the relay's local HTTP
       surface — that is the threat model, not a hypothetical. What it cannot do
       is make the relay produce authority: ``operator_cap`` is dropped from the
       body (the relay mints its own, and it has none for this runtime), and the
       only fields it forwards are the phone's unforgeable, single-use ones.
    2. Nothing in the machine's operator/device store is a signing key. The
       certificate is public data and the private half is on the phone, so "steal
       the store" is not a path to a signature at all.
    """
    rig = await _phone_over_relay(tmp_path, monkeypatch)
    try:
        gate_before = rig.live.handle._auto_approve
        forged_proof = mint_operator_cap().hex()
        reply = await rig.command(
            {
                "op": "slash_result",
                "command": "approvals",
                "args": "auto",
                "images": [],
                "operator_cap": forged_proof,
            }
        )
        assert reply.status_code != 200, reply.text
        assert rig.live.handle._auto_approve is gate_before, "a pushed capability was honoured"

        # And the store: a certificate, an id, a scope and a public point — no
        # private half anywhere, and no operator key beside them.
        from local_operator.operator import devices as device_store

        root = config_dir()
        stored = device_store.read_device(root, key_id_for(rig.device_point))
        assert stored is not None
        record = json.loads(device_store.device_path(root, stored.device_id).read_text())
        assert set(record) == {
            "v",
            "kind",
            "device_id",
            "name",
            "spki",
            "key_id",
            "scope",
            "iat",
            "exp",
            "operator_key_id",
            "certificate",
        }
        assert "PRIVATE" not in record["certificate"].upper()
        for path in device_store.devices_dir(root).iterdir():
            assert "private" not in path.read_text(encoding="utf-8").lower()
    finally:
        await rig.aclose()


@pytest.mark.asyncio
async def test_a_revoked_device_cannot_sign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The revocation list is consulted at the point the device id is known.

    ``verify_device_cert`` deliberately knows nothing about revocation — it checks
    a signature and an expiry — so the check lives where the identity becomes
    available (``server._device_cert_point``), against the ROOT-OWNED anchor's
    list. An operator who revokes a lost phone therefore loses nothing to the
    certificate still sitting readable under the config root.
    """
    from dataclasses import replace

    rig = await _phone_over_relay(tmp_path, monkeypatch)
    try:
        device_id = key_id_for(rig.device_point)
        anchor = rig.live.runtime._anchor_cache.get().anchor
        assert anchor is not None
        revoking = replace(anchor, devices=(({"device_id": device_id, "revoked": True}),))
        # The runtime reads the anchor through ONE cache, pinned at first need, so
        # the revocation is installed the way a real one lands: by making the
        # cached load itself carry the revoked list.
        from local_operator.operator.trust import AnchorLoad, anchor_path

        rig.live.runtime._anchor_cache.load = AnchorLoad(
            anchor=revoking,
            path=anchor_path(),
            root_owned=True,
            reason="",
            exists=True,
        )
        challenge = (await rig.challenge(action="loosen")).json()["challenge"]
        signature = rig.sign(action="loosen", request_id="", challenge=challenge)
        reply = await rig.command(
            {
                "op": "slash_result",
                "command": "approvals",
                "args": "auto",
                "images": [],
                "operator_sig": signature,
                "operator_key_id": device_id,
                "operator_cert": rig.certificate,
            }
        )
        assert reply.status_code != 200, reply.text
        assert rig.live.handle._auto_approve is False, "a revoked device loosened the gate"
    finally:
        await rig.aclose()


@pytest.mark.asyncio
async def test_a_paired_phone_is_offered_the_loosening_in_its_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report may not deny a command the connection could carry out.

    ``_connection_may_loosen`` used to answer ``local`` only, with a comment
    naming this as the single line stage D would widen. The phone declares its
    PAIRED certificate on the relay's auth frame, the runtime verifies it under
    the anchor, and the ``/approvals`` report then offers ``ask|auto`` — instead of
    sending the phone after a window it does not have, which was the dead end
    (UX round 2, U7/U9).

    Asserted on the PREDICATE rather than on the rendered sentence, and that is
    deliberate: the predicate is the widening, and the sentence it selects is
    pinned separately by ``test_the_capability_name_appears_only_where_it_has_to``
    (which drives the same sentence through both branches). Two pins, one fact.
    """
    rig = await _phone_over_relay(tmp_path, monkeypatch)
    try:
        remote = [c for c in rig.live.runtime._clients.values() if c.locality == "remote"]
        assert remote, "the relay's connection is not on the runtime"
        conn = remote[0]
        assert conn.device_certificate, "the relay declared no certificate"
        frame = {"op": "slash_result", "command": "approvals", "args": "default auto", "images": []}
        assert rig.live.runtime._connection_may_loosen(frame, conn) is True

        # AND IT IS THE CERTIFICATE THAT DID IT: the same connection with the
        # declaration removed is the conservative branch, so the widening is not
        # ``remote`` becoming unconditionally optimistic.
        conn.device_certificate = ""
        # ``is not True`` rather than ``is False``: this predicate never answers
        # ``False`` — a follower and a capable console must not be
        # indistinguishable by accident, so the distinction it draws is "proved"
        # versus "did not say".
        assert rig.live.runtime._connection_may_loosen(frame, conn) is not True
    finally:
        await rig.aclose()


def test_the_relays_own_spawn_path_registers_no_capability() -> None:
    """A SOURCE PIN on the fact the phone cell above no longer depends on.

    ``mobile/daemon.py``'s spawn builds the session runtime by hand and passes no
    ``--operator-fd``, so the relay's ``entry.operator_cap`` is always ``None``.
    Under the spawn-authority model that was a reachability GAP — the surface
    table promised a phone that could loosen and the code could not deliver it.
    Under revision 2 it is a property the design relies on, and the reason the
    device tier exists: the phone is a signer, not a capability holder.

    Pinned as a source fact rather than as a process, because the claim is about
    what the argv contains and a spawn would only show the symptom. If a future
    change DOES hand the relay a capability, this fails and the design document's
    phone row has to be re-argued deliberately.
    """
    source = (_TESTS_ROOT / "local_operator" / "mobile" / "daemon.py").read_text(encoding="utf-8")
    # Parsed rather than substring-matched: the module's PROSE explains why this
    # path has no descriptor ("it passes no `--operator-fd`"), and a naive
    # `"--operator-fd" not in source` would fail on the explanation instead of on
    # the code. An AST walk sees only what the interpreter would execute.
    tree = ast.parse(source)
    argv_literals = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert "--operator-fd" not in argv_literals, (
        "the relay's spawn now passes an operator descriptor; the phone's authority is "
        "supposed to be spawn-independent — re-argue the design before changing this"
    )
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "OPERATOR_FD_FLAG" not in names, "the relay names the descriptor flag in code"

    # And the ONE production caller of ``remember_operator_cap`` is still the real
    # spawner, so a capability cannot be registered anywhere else by accident.
    callers: list[str] = []
    for module in sorted((_TESTS_ROOT / "local_operator").rglob("*.py")):
        text = module.read_text(encoding="utf-8")
        if (
            re.search(r"\bremember_operator_cap\s*\(", text)
            and "def remember_operator_cap" not in text
        ):
            callers.append(module.relative_to(_TESTS_ROOT).as_posix())
    assert callers == ["local_operator/session/runtime/launch.py"], callers


@pytest.mark.asyncio
async def test_a_refused_card_reply_reaches_the_pane(tmp_path: Path) -> None:
    """The third door, closed (design round 2, D9).

    A pane that may not answer a card used to press APPROVE and watch nothing
    happen: the refusal arrives AFTER its approval handler has returned, and the
    arm that treats "the owner answered first" as an ordinary race swallowed it —
    no exception, no message, the card still parked and the tool call still
    blocked. Measured once with a real client on a real socket; pinned here by
    driving that arm against the same real client and the real runtime, because
    the arm is the unit that was wrong.

    The delivery half (a parked card reaching a follower's projection) is
    exercised by the desktop-route tests in this module and by
    ``tests/unit/server/test_desktop_sessions.py``; what those could not see is
    that the reply's refusal vanished, which is what this asserts — including
    that the sentence the operator gets is the CARD's, not a command's (UX U8).
    """
    from local_operator.harness.approval import (
        mint_operator_cap,
        reset_operator_caps_for_tests,
    )
    from local_operator.mobile.types import PendingRequest
    from local_operator.session.errors import OperatorAuthorityRequired

    reset_operator_caps_for_tests()  # nobody here spawned this runtime
    live = await _serve(tmp_path, operator_cap=mint_operator_cap())
    remote = None
    try:
        remote = await _follower(tmp_path, live.record)
        asked = asyncio.Event()
        surfaced: list[BaseException] = []
        answers: list[bool] = []

        async def answer_as_the_card_does(
            tool_name: str, description: str, job_id: str | None = None
        ) -> bool:
            """The card's two keystrokes, then it waits for a third.

            Call 1 is the operator pressing ALLOW — refused by the owner. Call 2
            is the same operator pressing DENY on the card that came back, and it
            has to reach the owner with NO repaint in between (agent review round
            4, R4-1 = QA Q8 = design D17 = UX U12: the re-armed card looked
            answerable and swallowed every answer). Anything after that waits,
            which is what a card does between keystrokes — a handler that
            answered immediately forever would spin the re-armed gate.
            """
            call = len(answers)
            answers.append(call != 1)
            if call == 0:
                asked.set()
            if call >= 2:
                await asyncio.Event().wait()
            return answers[-1]

        remote.set_approval_handler(answer_as_the_card_does)
        remote.set_gate_refusal_handler(surfaced.append)
        card = await _park_a_card(live.handle)
        parked = live.handle._fold.projection.pending
        assert parked is not None and parked.kind == "approval"
        pending = PendingRequest(
            request_id=parked.request_id,
            kind="approval",
            title=parked.title,
            detail=parked.detail,
        )
        # The state a delivered gate leaves behind: this pane owns the reply, and
        # the task answering it is the one under test.
        remote._gate_key = remote._gate_identity(pending)
        remote._gate_task = asyncio.current_task()
        await asyncio.wait_for(remote._run_approval(pending), 10)
        assert asked.is_set(), "the pane's handler was never reached — the pin is vacuous"
        assert surfaced, "the refusal vanished: the pane pressed APPROVE and saw nothing"
        refusal = surfaced[0]
        assert isinstance(refusal, OperatorAuthorityRequired)
        assert "still waiting" in str(refusal)
        assert "Denying it works from here" in str(refusal)
        # The sentence is not a consolation: the card really is still parked.
        assert live.handle._fold.projection.pending is not None
        assert not card.done()

        # AND THE PANE GETS ITS CARD BACK (UX review round 3, U12). The dock card
        # resolves on the keypress, so a refused Allow used to leave the pane with
        # no card, inert keys and a blocked tool call — while the copy told the
        # operator to deny from there. The gate re-arms, which is what makes that
        # sentence true rather than aspirational.
        for _ in range(100):
            if remote._gate_task is not None and not remote._gate_task.done():
                break
            await asyncio.sleep(0.02)
        assert remote._gate_task is not None, "the refused pane never got its card back"
        assert not remote._gate_task.done(), "the re-armed gate settled without an answer"
        assert remote._gate_task is not asyncio.current_task()
        assert remote._gate_key == remote._gate_identity(
            pending
        ), "the re-armed card's key was not restored, so an answer it posts is dropped"
        for _ in range(100):
            if len(answers) == 2:
                break
            await asyncio.sleep(0.02)
        assert len(answers) == 2, answers

        # AND THE DENY IT NAMES ACTUALLY LANDS — with NO push in between. The
        # key has to come back WITH the arm: an answer posted by the re-armed
        # task is discarded before it reaches the owner if ``_gate_key`` is left
        # unset, and no repaint is owed after a refusal (agent review round 4,
        # R4-1 = QA Q8 = design D17 = UX U12). The handler above answered DENY on
        # its second call, which is that keystroke; nothing here pushes a
        # projection, so the only way the owner's card can clear is the reply
        # this gate posts.
        for _ in range(200):
            if live.handle._fold.projection.pending is None:
                break
            await asyncio.sleep(0.02)
        assert (
            live.handle._fold.projection.pending is None
        ), "the deny from the re-armed card never reached the owner"
        # A deny is ordinary: it surfaced no refusal, and the card is settled.
        assert len(surfaced) == 1, surfaced
        assert card.done()

        # THE POSITIVE CONTROL (agent review round 2, R2-4; #1291's lesson that
        # a refusal nobody can turn into an acceptance proves nothing). Same
        # client, same arm, same card — the ONLY difference is that this process
        # now holds the capability for the runtime, i.e. it is the process that
        # started it. The reply goes through and the card resolves.
        from local_operator.harness.approval import remember_operator_cap

        await remote.dispose()
        held = live.runtime._operator_cap
        assert held is not None
        remember_operator_cap(live.record.pid, held)
        remote = await _follower(tmp_path, live.record)
        assert remote._client._authority_bearing, "the console did not present its capability"
        surfaced.clear()

        async def allow_again(tool_name: str, description: str, job_id: str | None = None) -> bool:
            return True

        # A SECOND card, because the deny above settled the first: the control is
        # about the arm and the capability, not about that card.
        second = await _park_a_card(live.handle)
        remote.set_approval_handler(allow_again)
        remote.set_gate_refusal_handler(surfaced.append)
        parked_second = live.handle._fold.projection.pending
        assert parked_second is not None
        pending = PendingRequest(
            request_id=parked_second.request_id,
            kind="approval",
            title=parked_second.title,
            detail=parked_second.detail,
        )
        remote._gate_key = remote._gate_identity(pending)
        remote._gate_task = asyncio.current_task()
        await asyncio.wait_for(remote._run_approval(pending), 10)
        assert not surfaced[1:], surfaced
        assert live.handle._fold.projection.pending is None, "the card was not answered"
        assert second.done()
    finally:
        if remote is not None:
            await remote.dispose()
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_a_parked_card_refused_twice_tells_the_pane_once(tmp_path: Path) -> None:
    """Beat-2 F-B: one notice per refusal STATE, not per refused attempt.

    The owner refuses EVERY answer this pane posts to a gate it cannot allow —
    deliberately — and the pane's re-arm puts the card back after each refusal
    (the test above pins that half). So one parked gate can be refused many
    times: the operator presses ALLOW twice, or a delta re-runs the ladder.
    Each attempt used to surface its own identical ``not applied —`` sentence,
    measured in the beat as 15+ verbatim copies beside a single parked card —
    a stream of new problems where there is one standing fact.

    Two halves, both over real sockets and the real runtime: the SAME gate
    refused twice speaks once, and a DIFFERENT gate refused after it speaks
    AGAIN — which is what keeps this a dedupe of a state rather than a mute
    switch.
    """
    from local_operator.harness.approval import (
        mint_operator_cap,
        reset_operator_caps_for_tests,
    )
    from local_operator.mobile.types import PendingRequest

    reset_operator_caps_for_tests()  # nobody here spawned this runtime
    live = await _serve(tmp_path, operator_cap=mint_operator_cap())
    remote = None
    try:
        remote = await _follower(tmp_path, live.record)
        surfaced: list[BaseException] = []
        first_seen = 0
        second_seen = 0
        hold_started = asyncio.Event()
        release_deny = asyncio.Event()
        deny_done = asyncio.Event()

        async def staged_card(tool_name: str, description: str, job_id: str | None = None) -> bool:
            """The operator's keystrokes, staged: ALLOW, ALLOW, DENY, ALLOW.

            Gate 1: ALLOW, ALLOW — the second press is the repeat under test —
            then HOLD, because a card does not answer itself. Gate 2: ALLOW
            once, then hold for the same reason.
            """
            nonlocal first_seen, second_seen
            if not deny_done.is_set():
                if first_seen < 2:
                    first_seen += 1
                    return True
                hold_started.set()
                await release_deny.wait()
                deny_done.set()
                return False
            if second_seen == 0:
                second_seen += 1
                return True
            await asyncio.Event().wait()
            return True

        remote.set_approval_handler(staged_card)
        remote.set_gate_refusal_handler(surfaced.append)

        card = await _park_a_card(live.handle)
        parked = live.handle._fold.projection.pending
        assert parked is not None and parked.kind == "approval"
        pending = PendingRequest(
            request_id=parked.request_id,
            kind="approval",
            title=parked.title,
            detail=parked.detail,
        )
        remote._gate_key = remote._gate_identity(pending)
        remote._gate_task = asyncio.current_task()
        await asyncio.wait_for(remote._run_approval(pending), 10)

        # The re-armed card's second ALLOW is refused too — and its refusal must
        # NOT surface a second copy of the sentence already on screen. The
        # hold_started event is the third handler call (the card between
        # keystrokes), which cannot start before the second refusal's arm ran.
        for _ in range(200):
            if hold_started.is_set():
                break
            await asyncio.sleep(0.02)
        assert hold_started.is_set(), "the re-armed gate never reached its third call"
        assert len(surfaced) == 1, (
            f"the same parked gate refused twice surfaced {len(surfaced)} notices; "
            "the verbatim repeat is the noise beat-2 F-B measured"
        )

        # The held card's DENY is ordinary and lands, settling gate 1.
        release_deny.set()
        for _ in range(200):
            if live.handle._fold.projection.pending is None:
                break
            await asyncio.sleep(0.02)
        assert live.handle._fold.projection.pending is None, "the deny never reached the owner"
        assert card.done()

        # A SECOND card is a NEW state: its refusal speaks again.
        second = await _park_a_card(live.handle)
        parked_second = live.handle._fold.projection.pending
        assert parked_second is not None
        pending_second = PendingRequest(
            request_id=parked_second.request_id,
            kind="approval",
            title=parked_second.title,
            detail=parked_second.detail,
        )
        remote._gate_key = remote._gate_identity(pending_second)
        remote._gate_task = asyncio.current_task()
        await asyncio.wait_for(remote._run_approval(pending_second), 10)
        for _ in range(200):
            if len(surfaced) == 2:
                break
            await asyncio.sleep(0.02)
        assert len(surfaced) == 2, surfaced
        assert second_seen == 1, "the second gate's handler was never reached — the pin is vacuous"
        second.cancel()
        gate_task = remote._gate_task
        if gate_task is not None:
            gate_task.cancel()
        await asyncio.gather(
            second, *([gate_task] if gate_task is not None else []), return_exceptions=True
        )
    finally:
        if remote is not None:
            await remote.dispose()
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_the_routed_default_is_a_capability_frame_and_only_the_capable_host_may_set_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_anchor: None
) -> None:
    """``/approvals default <mode>`` is authority-increasing SINCE 2026-10-23.

    The runtime used to DECLINE the persist half ("a runtime cannot edit the
    machine that launched it"), which made the frame ordinary and let any
    connection that merely held the record key ask for it. The sink now honours
    it — it writes ``tool_approval_mode`` through this process's settings facade,
    which loosens every live session that never chose — so the frame demands the
    same proof the bare ``auto`` form does.

    Driven on real sockets, in both directions, because the property is the
    SOCKET's: a console that holds the capability gets the write; a record-key
    follower is refused and the file is untouched. Before the reclassification
    the follower's frame reached the sink and the file changed.

    ``no_anchor`` keeps the follower's refusal on the "no operator authority
    here" branch regardless of whether this machine has run ``lop operator
    init`` — the same host fact the sentence turns on.
    """
    from local_operator.harness.approval import mint_operator_cap

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    cap = mint_operator_cap()
    live = await _serve(tmp_path, operator_cap=cap)
    console = follower = None
    try:
        # Dialled WITH the capability and presenting it on the frame — the same
        # route ``test_the_console_holding_the_capability_loosens_the_gate``
        # exercises for the bare ``auto`` form.
        console = await _dial(live.record, client="daemon", cap=cap)
        capable = await _send(
            console,
            None,
            {
                "op": "slash_result",
                "command": "approvals",
                "args": "default auto",
                "images": [],
                "operator_cap": console.proof(cap),
            },
        )
        assert capable.get("op") != "error", capable
        capable_text = str(capable.get("data", {}).get("text", ""))
        assert "tool approvals: auto" in capable_text, capable_text
        assert "tool_approval_mode" in capable_text, capable_text
        assert "other conversations with their own choice keep it" in capable_text, capable_text
        # THE WRITE REALLY HAPPENED, read back from the file rather than trusted
        # from the receipt.
        assert ConfigManager(tmp_path).get_config_value("tool_approval_mode") == "auto"

        # The refused frame reaches no sink: put the file back to `ask` first,
        # so "still ask" is evidence rather than the value the capable call left.
        ConfigManager(tmp_path).set_config_value("tool_approval_mode", "ask")
        follower = await _dial(live.record, client="attach")
        unproved = await _send(
            follower,
            None,
            {"op": "slash_result", "command": "approvals", "args": "default auto", "images": []},
        )
        assert unproved["op"] == "error", unproved
        assert _REFUSAL.split(" — ")[0] in unproved["message"], unproved
        assert ConfigManager(tmp_path).get_config_value("tool_approval_mode") == "ask"
    finally:
        if console is not None:
            console.close()
        if follower is not None:
            follower.close()
        await live.close(tmp_path)


# ---------------------------------------------------------------------------
# Revision 2: the OPERATOR source, on the real socket
# ---------------------------------------------------------------------------

#: The domain the revision-2 source is exercised in. Everything here drives the
#: production seams — the real runtime, the real ``operator_challenge`` op, the
#: real signer — because the claim is about what a surface that did NOT spawn the
#: runtime can do over the wire, and a fabricated frame would prove nothing about
#: the challenge binding.


def _install_operator_key(config_root: Path) -> Any:
    """A real operator key in this process's store, plus the anchor for it.

    The ``file-only`` backend, deliberately: it is a real ES256 backend rather
    than a double, and it is the only one a test may use — the Secure Enclave
    cannot even be CREATED in a throwaway keychain (measured: every attribute
    shape returns ``errSecParam``; see ``operator/keychain.py``), and writing the
    operator's login keychain is forbidden. The staged anchor is written exactly
    as ``lop operator init`` leaves it, which is what the signer resolves its
    backend from.
    """
    from local_operator.operator.keychain import FILE_ONLY
    from local_operator.operator.sign import anchor_for_handle, create_key
    from local_operator.operator.trust import anchor_bytes, staging_path

    handle = create_key(config_root=config_root, preference=FILE_ONLY)
    anchor = anchor_for_handle(handle, label="seam-test")
    staged = staging_path(config_root)
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_bytes(anchor_bytes(anchor))
    return anchor


def _sign_for(config_root: Path, challenge: str, purpose: str, session_id: str) -> dict[str, str]:
    from local_operator.operator.sign import sign_challenge

    return sign_challenge(
        challenge=challenge,
        purpose=purpose,
        config_root=config_root,
        session_id=session_id,
    ).as_json()


async def _challenge(conn: _Conn, *, action: str, request_id: str = "") -> str:
    reply = await _send(
        conn, None, {"op": "operator_challenge", "action": action, "request_id": request_id}
    )
    # AN ``ack`` FRAME, and the op name is asserted because it is load-bearing:
    # the client's reader routes replies only for ``ack``/``error``/``result``, so
    # a novel op name here would tear down the whole connection and take the
    # caller's in-flight request with it.
    assert reply["op"] == "ack", reply
    assert reply["expires_s"] == 30, reply
    challenge = reply["challenge"]
    assert is_wire_hex(challenge), reply
    return challenge


@pytest.mark.asyncio
async def test_the_record_advertises_the_operator_signature_capability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The negotiation string a client gates its challenge request on.

    Advertised UNCONDITIONALLY, including on a host with no anchor installed:
    verification needs only the anchor's public half, so the honest answer to
    "can you check a signature" is yes everywhere, and an owner that answered
    "unsupported" would send a reader to a remedy that does not exist.
    """
    from local_operator.session.runtime.types import OPERATOR_SIGNATURE_CAPABILITY

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    live = await _serve(tmp_path, operator_cap=mint_operator_cap())
    try:
        assert OPERATOR_SIGNATURE_CAPABILITY in live.record.capabilities
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_an_operator_signature_loosens_a_runtime_this_process_never_spawned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE CAPABILITY RESTORATION, at the seam.

    A connection with NO spawn capability — the state an attached pane, the
    desktop backend for a session it did not engage, the CLI on a
    background-started run and (stage D) the phone are all in — loosens the gate
    by signing the runtime's own per-action challenge. The gate really moves: the
    assertion is on the next decision parking nothing, not on the flag alone.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    reset_operator_caps_for_tests()  # nobody here spawned this runtime
    anchor = _install_operator_key(config_dir())
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    try:
        conn = await _dial(live.record)  # no capability, no handshake
        challenge = await _challenge(conn, action="loosen")
        signature = _sign_for(config_dir(), challenge, "loosen", live.record.session_id)
        reply = await _send(
            conn,
            None,
            {
                "op": "slash_result",
                "command": "approvals",
                "args": "auto",
                "images": [],
                "operator_sig": signature["sig"],
                "operator_key_id": signature["key_id"],
            },
        )
        assert reply["op"] == "result", reply
        assert live.handle._auto_approve is True, "the signature did not loosen the gate"
        assert await live.handle._approval_gate("bash", "rm -rf build/") is True
        assert live.handle._fold.projection.pending is None
        conn.close()
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_a_replayed_signature_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A captured signature has exactly ONE use, because its challenge is spent.

    Replay is refused as a category rather than case by case: the challenge entry
    is popped by the first frame that presents a signature for it, before the
    signature is even checked, so the second presentation finds nothing to verify
    against and is refused. The gate must be UNMOVED afterwards — a refusal that
    still loosened would be the worst of both.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    reset_operator_caps_for_tests()
    anchor = _install_operator_key(config_dir())
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    try:
        conn = await _dial(live.record)
        challenge = await _challenge(conn, action="loosen")
        signature = _sign_for(config_dir(), challenge, "loosen", live.record.session_id)
        frame = {
            "op": "slash_result",
            "command": "approvals",
            "args": "auto",
            "images": [],
            "operator_sig": signature["sig"],
            "operator_key_id": signature["key_id"],
        }
        first = await _send(conn, None, dict(frame))
        assert first["op"] == "result", first
        assert live.handle._auto_approve is True

        # Put the gate back so the SECOND frame has something to change: if the
        # replay were honoured, this assertion below would catch it rather than
        # being masked by the state the first frame left.
        live.handle._auto_approve = False
        second = await _send(conn, None, dict(frame))
        assert second["op"] == "error", second
        assert second.get("error_code") == "operator_authority_required", second
        assert live.handle._auto_approve is False, "a replayed signature moved the gate"
        conn.close()
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_a_signature_is_bound_to_the_action_it_was_minted_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A challenge asked for one action cannot authorise the other.

    The ``action`` is derived from the FRAME by the runtime and bound into the
    signed message, so a client cannot ask for an ``approve`` challenge and
    present it on a loosening command — and the challenge is keyed by
    ``(action, request_id)``, so there is not even an entry to find.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    reset_operator_caps_for_tests()
    anchor = _install_operator_key(config_dir())
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    try:
        conn = await _dial(live.record)
        challenge = await _challenge(conn, action="approve")
        signature = _sign_for(config_dir(), challenge, "approve", live.record.session_id)
        reply = await _send(
            conn,
            None,
            {
                "op": "slash_result",
                "command": "approvals",
                "args": "auto",
                "images": [],
                "operator_sig": signature["sig"],
                "operator_key_id": signature["key_id"],
            },
        )
        assert reply["op"] == "error", reply
        assert live.handle._auto_approve is False, "an approve signature loosened the gate"
        conn.close()
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_a_forged_device_certificate_cannot_approve_a_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The device tier's forgery case, end to end: a certificate with no operator signature.

    The attacker's certificate is not malformed — it is a correct envelope over
    their OWN real P-256 key — and it dies where it must: ``verify_device_cert``
    checks an operator signature the attacker cannot produce, so the card stays
    parked and the next gated call parks again.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    reset_operator_caps_for_tests()
    from local_operator.operator.keychain import FileKeyBackend
    from local_operator.operator.verify import DeviceCert

    anchor = _install_operator_key(config_dir())
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    try:
        parked = await _park_a_card(live.handle)
        pending = live.handle._fold.projection.pending
        assert pending is not None
        attacker = FileKeyBackend(config_dir() / "attacker.pem").create()
        forged = DeviceCert(
            device_id="stolen-phone",
            spki=attacker.spki,
            label="not the operator's device",
            issued_at=int(time.time()) - 5,
            not_after=int(time.time()) + 3600,
        ).encode(signature=b"\x30\x06\x02\x01\x01\x02\x01\x01")

        conn = await _dial(live.record)
        challenge = await _challenge(conn, action="approve", request_id=pending.request_id)
        signature = _sign_for(config_dir(), challenge, "approve", live.record.session_id)
        reply = await _send(
            conn,
            None,
            {
                "op": "approval_answer",
                "request_id": pending.request_id,
                "approved": True,
                "operator_sig": signature["sig"],
                "operator_key_id": signature["key_id"],
                "operator_cert": forged,
            },
        )
        assert reply["op"] == "error", reply
        assert reply.get("error_code") == "operator_authority_required", reply
        assert live.handle._fold.projection.pending is not None, "the forged card was answered"
        assert not parked.done()
        conn.close()
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_a_challenge_cannot_be_spent_on_another_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-CONNECTION, like the capability proof it sits beside.

    A relay — or an attacker who merely read the record and dialled its own
    socket — can have a challenge minted for ITSELF, but the signature harvested
    on one connection is presented on another with no challenge behind it. That is
    what stops the relay becoming a minting service even before stage D narrows
    its body scrub.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    reset_operator_caps_for_tests()
    anchor = _install_operator_key(config_dir())
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    try:
        # ATTACH, not the default daemon kind: the runtime keeps exactly ONE
        # daemon connection and REPLACES it on a second dial (measured: the first
        # dial is dropped with reason "daemon replaced"), which would make this
        # test read a torn-down socket rather than a cross-connection refusal.
        # Attach connections multiplex up to ``ATTACH_MAX_CLIENTS``, which is the
        # shape a second surface actually has.
        first = await _dial(live.record, client="attach")
        second = await _dial(live.record, client="attach")
        challenge = await _challenge(first, action="loosen")
        signature = _sign_for(config_dir(), challenge, "loosen", live.record.session_id)
        reply = await _send(
            second,
            None,
            {
                "op": "slash_result",
                "command": "approvals",
                "args": "auto",
                "images": [],
                "operator_sig": signature["sig"],
                "operator_key_id": signature["key_id"],
            },
        )
        assert reply["op"] == "error", reply
        assert live.handle._auto_approve is False
        first.close()
        second.close()
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_a_connection_to_a_runtime_with_no_anchor_is_refused_with_the_typed_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_anchor: None
) -> None:
    """No anchor means no operator source, and the refusal is the typed one.

    The runtime must keep serving a host that has not run ``lop operator
    install`` — that is a fresh install — and the answer to a signature offered
    there is a refusal, not a crash and not a silent pass.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    reset_operator_caps_for_tests()
    anchor = _install_operator_key(config_dir())
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=None)
    try:
        conn = await _dial(live.record)
        challenge = await _challenge(conn, action="loosen")
        signature = _sign_for(config_dir(), challenge, "loosen", live.record.session_id)
        reply = await _send(
            conn,
            None,
            {
                "op": "slash_result",
                "command": "approvals",
                "args": "auto",
                "images": [],
                "operator_sig": signature["sig"],
                "operator_key_id": signature["key_id"],
            },
        )
        assert reply["op"] == "error", reply
        # THE UNCONFIGURED CODE, and it is the one a PHONE can act on: the relay
        # forwards the typed code, so a remote surface that receives it can say
        # "that machine has not installed its operator authority" rather than
        # re-reading English that has already been rewritten twice
        # (UX round 6, U1 + U6).
        assert reply.get("error_code") == "operator_authority_unconfigured", reply
        assert "one approval and one admin password prompt" in reply.get("message", ""), reply
        assert live.handle._auto_approve is False
        conn.close()
    finally:
        await live.close(tmp_path)
        del anchor


@pytest.mark.asyncio
async def test_a_local_connection_needs_an_anchor_to_set_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_anchor: None
) -> None:
    """The anchor is what makes a LOCAL connection able to loosen (revision 2 §3).

    ``/approvals default auto`` is authority-increasing, so a pane attached to
    another process's runtime may set the machine default only when this machine
    has an operator anchor it can sign with. With one, the write lands; without
    one, the refusal names the consent route and the file is untouched.

    ``no_anchor`` for the same reason as the routed-default cell above: the
    ``bare`` runtime's refusal must not depend on whether THIS machine has run
    ``lop operator init``.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    reset_operator_caps_for_tests()
    anchor = _install_operator_key(config_dir())
    lived = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    bare = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=None)
    try:
        conn = await _dial(lived.record, client="attach")
        try:
            # A local pane signs the runtime's own challenge — the one presence
            # gesture that makes it the operator here (revision 2 §3).
            challenge = await _challenge(conn, action="loosen")
            signature = _sign_for(config_dir(), challenge, "loosen", lived.record.session_id)
            reply = await _send(
                conn,
                None,
                {
                    "op": "slash_result",
                    "command": "approvals",
                    "args": "default auto",
                    "images": [],
                    "operator_sig": signature["sig"],
                    "operator_key_id": signature["key_id"],
                },
            )
            assert reply["op"] != "error", reply
            assert ConfigManager(tmp_path).get_config_value("tool_approval_mode") == "auto"
        finally:
            conn.close()

        # Back to `ask`, so the refusal cell cannot pass on the value above.
        ConfigManager(tmp_path).set_config_value("tool_approval_mode", "ask")
        conn = await _dial(bare.record, client="attach")
        try:
            refused = await _send(
                conn,
                None,
                {
                    "op": "slash_result",
                    "command": "approvals",
                    "args": "default auto",
                    "images": [],
                },
            )
            assert refused["op"] == "error", refused
            assert _REFUSAL.split(" — ")[0] in refused["message"], refused
            assert ConfigManager(tmp_path).get_config_value("tool_approval_mode") == "ask"
        finally:
            conn.close()
    finally:
        await bare.close(tmp_path)
        await lived.close(tmp_path)


# ---------------------------------------------------------------------------
# The round-6 remediation's own controls, on the production paths
# ---------------------------------------------------------------------------


def _read_staged_as_root_owned(config_root: Path) -> Any:
    """The staged anchor, reported the way an INSTALLED one is.

    A real anchor is a root-owned file at a constant path, which this test cannot
    create (and must not: writing it needs ``sudo``, which would raise a password
    prompt on the operator's screen). So the root-owned FACT is supplied at the one
    seam the runtime reads — ``trust.load_anchor`` — and the anchor itself is the
    real file ``lop operator init`` stages, parsed by the real parser.

    The file, not a fabricated object, is the point: a revocation is an EDIT to
    that file, and the cell below has to be able to make one land.
    """
    import json as _json

    from local_operator.operator.trust import (
        AnchorLoad,
        OperatorAnchor,
        anchor_path,
        staging_path,
    )

    body = _json.loads(staging_path(config_root).read_text())
    parsed = OperatorAnchor.from_json(body)
    assert parsed is not None, "the rig staged an anchor the product cannot parse"
    return AnchorLoad(anchor=parsed, path=anchor_path(), root_owned=True, exists=True, reason="ok")


@pytest.mark.asyncio
async def test_a_revocation_written_to_the_anchor_reaches_a_RUNNING_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE CELL AGENT REVIEW ROUND 6 (R6-1) ASKED FOR, on the production path.

    What was measured before this fix, on a file-backed anchor supplied at the one
    seam the code reads: a runtime loosened the gate BEFORE and AFTER the anchor
    file was edited to revoke that device (``load_anchor`` calls: 1), while a
    runtime started after the edit was refused. The revocation list was real,
    honoured, and read exactly once per runtime lifetime — so a stolen phone whose
    revocation the operator had installed kept loosening and approving for as long
    as those sessions lived, which the design's own words make days.

    Both halves of the fix are asserted, because either alone would be a different
    bug: the revocation LANDS on a runtime that is already running, and it lands
    THROUGH the window rather than per frame (the sibling cell below pins that).
    The shortcut the original cell took — writing ``runtime._anchor_cache.load``
    directly — is deliberately NOT used: no production path does that, so it was a
    negative control for nothing.
    """
    import json as _json

    from local_operator.operator import trust
    from local_operator.operator.trust import staging_path
    from local_operator.session.runtime import server as server_module

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    calls = {"n": 0}

    def root_owned(uid: int | str | None = None) -> Any:
        calls["n"] += 1
        return _read_staged_as_root_owned(config_dir())

    monkeypatch.setattr(trust, "load_anchor", root_owned)
    # THE WINDOW, made to elapse rather than slept through: patched BEFORE the
    # runtime exists, so this drives the production refresh branch rather than
    # adding thirty seconds to the suite. The sibling cell is the control that the
    # shipped window still pins.
    monkeypatch.setattr(server_module, "_ANCHOR_REFRESH_S", 0.0)

    _install_operator_key(config_dir())
    device_key, device_point = await _new_device_key()
    certificate = _issue_device_certificate(config_dir(), device_point, label="test phone")
    _store_device(config_dir(), device_spki=device_point, certificate=certificate)
    device_id = key_id_for(device_point)

    live = await _serve(tmp_path, operator_cap=None)
    try:
        conn = await _dial(live.record)

        async def loosen() -> dict[str, Any]:
            challenge = await _challenge(conn, action="loosen")
            signature = _device_signature(
                device_key,
                action="loosen",
                session_id=live.record.session_id,
                request_id="",
                challenge=challenge,
            )
            return await _send(
                conn,
                None,
                {
                    "op": "slash_result",
                    "command": "approvals",
                    "args": "auto",
                    "images": [],
                    "operator_sig": signature,
                    "operator_key_id": key_id_for(device_point),
                    "operator_cert": certificate,
                },
            )

        # (1) BEFORE. A refusal that was always going to happen would prove nothing.
        allowed = await loosen()
        assert allowed["op"] == "result", allowed
        assert live.handle._auto_approve is True

        # (2) THE OPERATOR REVOKES IT, exactly as `lop operator devices --revoke`
        # lands it: the anchor file gains the revocation list, and the two anchors
        # the design has are then in the state U5 measured (the root-owned list says
        # revoked, the local record does not).
        live.handle._auto_approve = False
        body = _json.loads(staging_path(config_dir()).read_text())
        body["devices"] = [{"device_id": device_id, "revoked": True}]
        staging_path(config_dir()).write_text(_json.dumps(body))
        before = calls["n"]

        # (3) AFTER, on the SAME running runtime.
        refused = await loosen()
        assert refused["op"] == "error", refused
        assert live.handle._auto_approve is False, "a revoked device still loosened the gate"
        assert calls["n"] > before, "the anchor was never re-read, so no revocation can land"
        conn.close()
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_the_shipped_window_still_reads_the_anchor_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_anchor: None
) -> None:
    """The control for the cell above: the pin is still a pin inside the window.

    Asserted separately so a revocation cell cannot be read as proof that the
    read-once property is gone. Re-reading per frame is the thing the original
    cache existed to prevent — a same-uid subject that could make a runtime read
    the root-owned file on demand — and this is the number that says it still
    cannot.
    """
    from local_operator.operator import trust

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    calls = {"n": 0}
    absent = trust.load_anchor

    def counting(uid: int | str | None = None) -> Any:
        calls["n"] += 1
        return absent(uid)

    monkeypatch.setattr(trust, "load_anchor", counting)
    # The SHIPPED window is deliberately left alone, and the runtime takes it from
    # `server._ANCHOR_REFRESH_S`.
    live = await _serve(tmp_path, operator_cap=None)
    try:
        conn = await _dial(live.record)
        # THREE SIGNATURE FRAMES, not three challenges: only a frame that presents a
        # signature reaches the anchor at all (the verdict is what consults it), and
        # a cell that asked for three challenges would count zero reads and prove
        # nothing. The signature is a real one over a real challenge, so the frames
        # reach the verdict rather than being refused before it.
        _install_operator_key(config_dir())
        device_key, device_point = await _new_device_key()
        certificate = _issue_device_certificate(config_dir(), device_point, label="test phone")
        for _ in range(3):
            challenge = await _challenge(conn, action="loosen")
            reply = await _send(
                conn,
                None,
                {
                    "op": "slash_result",
                    "command": "approvals",
                    "args": "auto",
                    "images": [],
                    "operator_sig": _device_signature(
                        device_key,
                        action="loosen",
                        session_id=live.record.session_id,
                        request_id="",
                        challenge=challenge,
                    ),
                    "operator_key_id": key_id_for(device_point),
                    "operator_cert": certificate,
                },
            )
            assert reply["op"] == "error", reply
        assert calls["n"] == 1, (
            "the anchor was re-read inside the shipped window; the read-once pin is "
            "what stops a same-uid subject forcing a disk read per frame"
        )
        conn.close()
    finally:
        await live.close(tmp_path)


def test_a_symlinked_anchor_path_reports_the_redirect_not_a_missing_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6-6: a redirected path was reported as "no anchor installed".

    Measured before the fix: an anchor that is PRESENT but behind a symlinked
    component took ``exists=False``, so the level report said
    ``spawn-capability-only`` — the level for a host that never installed one —
    while the reason field said "a component of the anchor path is a symbolic
    link". Two states the report exists to distinguish, reported as one.
    """
    from local_operator.operator import trust

    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real)
    (real / "501.json").write_text("{}")
    monkeypatch.setattr(trust, "anchor_path", lambda uid=None: linked / "501.json")

    loaded = trust.load_anchor()
    assert loaded.usable is False
    assert loaded.exists is True, "a present-but-redirected anchor is not a missing one"
    assert "symbolic link" in loaded.reason, loaded.reason
    from local_operator.operator import authority_level_load

    level, _ = authority_level_load()
    assert level == "anchor-unpinned", level


@pytest.mark.asyncio
async def test_the_live_challenge_count_is_bounded_across_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6-4: the per-connection maximum bounded a socket, not the SUBJECT.

    ``_MAX_CHALLENGES_PER_CONN`` is eight, and the party this predicate gates is the
    one that can read the session record's ``control_key`` and therefore dial as many
    connections as it likes — eight live challenges each, unbounded in aggregate. The
    design already accepts denial from that subject rather than escalation, so this is
    not an escalation either; it is the difference between a bounded denial and an
    unbounded one, and it is now a term this cell can measure.
    """
    from local_operator.session.runtime import server as server_module

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    live = await _serve(tmp_path, operator_cap=None)
    try:
        cap = server_module._MAX_LIVE_CHALLENGES
        per_conn = server_module._MAX_CHALLENGES_PER_CONN
        conns = []
        minted = 0
        exhausted = False
        # Enough connections to exceed the aggregate with room to spare, each one
        # filled to its own per-connection maximum first.
        for _ in range(cap // per_conn + 2):
            conn = await _dial(live.record)
            conns.append(conn)
            for _ in range(per_conn):
                if minted >= cap:
                    exhausted = True
                    break
                reply = await _send(
                    conn, None, {"op": "operator_challenge", "action": "loosen", "request_id": ""}
                )
                if reply["op"] == "error":
                    exhausted = True
                    break
                minted += 1
            if exhausted:
                break
        assert minted == cap, f"the aggregate bound is not {cap}: minted {minted}"
        assert exhausted, "the aggregate bound never fired"
        # ...and the refusal is the aggregate one, not the per-connection one, so a
        # reader can tell the two apart.
        conn = await _dial(live.record)
        conns.append(conn)
        refused = await _send(
            conn, None, {"op": "operator_challenge", "action": "loosen", "request_id": ""}
        )
        assert refused["op"] == "error", refused
        assert "this runtime" in refused["message"], refused
        for conn in conns:
            conn.close()
    finally:
        await live.close(tmp_path)


def test_the_prompt_copy_is_wired_at_the_surfaces_that_can_show_it() -> None:
    """UX round 6, U3 = design round 6, D3: the sentence reached nobody.

    ``effect_copy`` builds "Authorise the operator key to LOOSEN the approval gate
    of <session>", ``AttachClient`` fires it through ``on_operator_prompt``, and NO
    production construction site passed that callback — so it took the fallback
    branch and became a log line, while the design doc claimed the mitigation was
    shipped. The OS sheet cannot carry the copy either
    (``SecKeyCreateSignature`` takes no parameters dictionary and
    ``kSecUsePrompt``/``kSecUseOperationPrompt`` was deprecated in macOS 11), so
    these call sites ARE the mitigation.

    Pinned as a source fact rather than by driving a pane, for the reason the relay
    spawn pin gives: the claim is about which arguments a production constructor is
    CALLED with, and building an attached session to observe one log line would test
    the logging, not the wiring. ``AttachClient``'s own handling of the callback is
    covered directly in ``tests/unit/mobile/test_attach_client.py``.

    AND THIS CELL IS ONLY HALF THE CHAIN (agent review round 7, M-4, which mutation-
    tested it): gutting ``OperatorApp._on_operator_prompt`` leaves this green while
    the copy reaches nobody, because a pane with a handler installed takes no
    fallback log. The PAINT half is driven where the paint happens —
    ``tests/unit/tui/test_approvals_ux.py::
    test_the_signature_prompt_copy_is_painted_where_a_human_can_read_it`` — so the
    chain is covered end to end: this cell says the argument is passed, that one
    says the argument is used.

    THE CONSTRUCTION SITE MOVED, and the fold that moved it is why this cell now
    accepts two callees (fold of ``main`` into ``feat/mesh-network``): the pane no
    longer names ``AttachClient`` at all, because a viewer's class is the OWNER's
    decision (``LocalOwner.make_client`` builds ``AttachClient``, a remote owner
    builds ``RemoteSessionClient``), and both implementations forward ``**kwargs``
    to their client. The claim this cell guards was always about the ARGUMENT
    rather than the callee, so pinning the ``make_client`` attribute keeps the
    identical teeth — drop the callback and this fails — while the type-named
    shape would have made it assert the opposite of the mesh's design.
    """
    client_source = (_TESTS_ROOT / "local_operator" / "session" / "attached.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(client_source)
    # Either spelling of "this is a client construction": the type name, and the
    # owner factory the mesh introduced. A scan that matched neither is reported as
    # the empty scan it is (below) rather than passing silently.
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "AttachClient")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "make_client")
        )
    ]
    assert calls, "the pane no longer constructs a client here; re-argue this pin"
    assert any(
        keyword.arg == "on_operator_prompt" for call in calls for keyword in call.keywords
    ), "the attached pane does not pass on_operator_prompt, so the copy is a log line again"

    app_source = (_TESTS_ROOT / "local_operator" / "tui" / "app.py").read_text(encoding="utf-8")
    app_tree = ast.parse(app_source)
    # The app arms its callbacks through the same guarded `getattr`-then-call shape
    # the cancel and recall handlers use, so the call is a NAME, not an attribute
    # access — asserted as such rather than pattern-matched on the name alone, which
    # would pass on the `getattr` string itself.
    called = {
        node.func.id
        for node in ast.walk(app_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert (
        "set_operator_prompt_notice" in called
    ), "nothing installs the pane's prompt handler, so the copy has nowhere to land"


@pytest.mark.asyncio
async def test_a_site_decide_challenge_needs_the_checked_card_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #3938 review U5: an operator client from before the signer's site-card
    check would sign whatever card it was shown, so the node mints a ``decide``
    challenge for a ``site:v1:`` target only when the request says the card was
    checked (``site_card_verified``). An old client — or a phone — is refused
    with the sentence that names where to answer; every other decide target is
    unchanged."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    reset_operator_caps_for_tests()
    anchor = _install_operator_key(config_dir())
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    try:
        conn = await _dial(live.record, client="attach")
        site_target = "a-1#site:v1:" + "ab" * 32 + "#approve"
        old = await _send(
            conn, None, {"op": "operator_challenge", "action": "decide", "request_id": site_target}
        )
        assert old["op"] == "error", old
        assert "updated to the latest release" in str(old), old
        current = await _send(
            conn,
            None,
            {
                "op": "operator_challenge",
                "action": "decide",
                "request_id": site_target,
                "site_card_verified": True,
            },
        )
        assert current["op"] == "ack" and is_wire_hex(current["challenge"]), current
        # A Team Bridge decision needs no marker (no site card to check).
        bridge = await _challenge(conn, action="decide", request_id="a-2#bmsg_1#approve")
        assert bridge
        # And the old client's next step — the decide frame, unsigned — is
        # refused with the same site-specific sentence, not the generic one.
        refused = await _send(
            conn,
            None,
            {
                "op": "bridge_decide",
                "ask_id": "a-1",
                "question_id": "site:v1:" + "ab" * 32,
                "word": "approve",
            },
        )
        assert refused["op"] == "error", refused
        assert "not from a phone or the node itself" in str(refused), refused
        conn.close()
    finally:
        await live.close(tmp_path)


# ---------------------------------------------------------------------------
# Touch ID presence window (15-minute default window on SE presence anchors)
#
# These tests inject a SYNTHETIC `secure-enclave` `OperatorAnchor` into
# `RuntimeServer(operator_anchor=...)` and also stub `trust.load_anchor` to the
# same test anchor so nothing on this machine's `/Library` anchor is ever read.
# The window key here is an in-memory `cryptography` P-256 keypair (real ES256
# ECDSA signatures, zero keyagent subprocesses, zero Touch ID prompts).
# ---------------------------------------------------------------------------


class _WindowRig:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        from local_operator.operator import trust as trust_mod
        from local_operator.operator.trust import OperatorAnchor
        from local_operator.operator.verify import (
            WindowGrant,
            key_id_for,
            signed_message,
        )

        self._sign_fn = lambda msg: msg  # replaced below with bound private key

        def _spki(priv: Any) -> bytes:
            return priv.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)

        self.main_priv = ec.generate_private_key(ec.SECP256R1())
        self.window_priv = ec.generate_private_key(ec.SECP256R1())
        self.main_spki = _spki(self.main_priv)
        self.window_spki = _spki(self.window_priv)
        self.window_key_id = key_id_for(self.window_spki)
        now = int(time.time())
        self.grant = WindowGrant(
            anchor_key_id=key_id_for(self.main_spki),
            spki=self.window_spki,
            issued_at=now,
            not_after=now + 900,
        )
        grant_sig = self.main_priv.sign(self.grant.payload(), ec.ECDSA(hashes.SHA256()))
        self.token = self.grant.encode(signature=grant_sig)
        self.anchor = OperatorAnchor(
            key_id=key_id_for(self.main_spki),
            spki=self.main_spki,
            backend="secure-enclave",
            presence=True,
            label="window-seam-test",
            created_at=now,
        )
        loaded = trust_mod.AnchorLoad(
            anchor=self.anchor,
            path=tmp_path / "anchor.json",
            root_owned=True,
            reason="injected test anchor",
            exists=True,
        )
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(trust_mod, "load_anchor", lambda uid=None: loaded)
        self._ec = ec
        self._hashes = hashes
        self._signed_message = signed_message

    def fields_for(
        self, *, action: str, request_id: str, challenge: str, session_id: str
    ) -> dict[str, Any]:
        message = self._signed_message(
            action=action, session_id=session_id, request_id=request_id, challenge=challenge
        )
        sig = self.window_priv.sign(message, self._ec.ECDSA(self._hashes.SHA256()))
        return {
            "operator_sig": sig.hex(),
            "operator_key_id": self.window_key_id,
            "operator_window_cert": self.token,
        }


async def _challenge_ack(
    conn: _Conn, *, action: str, request_id: str = "", **extra: Any
) -> dict[str, Any]:
    reply = await _send(
        conn,
        None,
        {"op": "operator_challenge", "action": action, "request_id": request_id, **extra},
    )
    assert reply["op"] == "ack", reply
    return reply


@pytest.mark.asyncio
async def test_presence_window_rides_across_cards_and_sessions_and_keeps_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One window cert admits different cards' fresh per-challenge window signatures.

    Also proves: replay of the SAME bytes on the same connection is refused
    (single-use challenge popped), a burst of 5 rapid sequential approvals never
    trips challenge caps, and unspent-challenge caps themselves are unchanged.
    """
    from local_operator.session.runtime.server import _MAX_CHALLENGES_PER_CONN

    rig = _WindowRig(tmp_path, monkeypatch)
    reset_operator_caps_for_tests()
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=rig.anchor)
    try:
        conn = await _dial(live.record, client="attach")
        captured_first_frame: dict[str, Any] | None = None

        for idx in range(5):
            parked = await _park_a_card(live.handle)
            pending = live.handle._fold.projection.pending
            assert pending is not None
            request_id = pending.request_id
            ack = await _challenge_ack(conn, action="approve", request_id=request_id)
            assert ack["presence_window_s"] == 900, ack
            fields = rig.fields_for(
                action="approve",
                request_id=request_id,
                challenge=ack["challenge"],
                session_id=live.record.session_id,
            )
            frame = {
                "op": "approval_answer",
                "request_id": request_id,
                "approved": True,
                **fields,
            }
            if idx == 0:
                captured_first_frame = dict(frame)
            reply = await _send(conn, None, frame)
            assert reply["op"] == "ack", reply
            assert await asyncio.wait_for(parked, 5) is True
            assert live.handle._fold.projection.pending is None

        # Replay the FIRST approved card's exact frame bytes on the same socket:
        # refused because its challenge was already popped (and its card is gone).
        assert captured_first_frame is not None
        replay = await _send(conn, None, dict(captured_first_frame))
        assert replay["op"] == "error", replay
        assert replay.get("error_code") == "operator_authority_required", replay

        # Unspent challenge bounds are UNCHANGED by warm windows: sequential
        # spend left 0 outstanding; minting _MAX_CHALLENGES_PER_CONN unspent on
        # this connection succeeds, and one more is refused.
        minted = 0
        for n in range(_MAX_CHALLENGES_PER_CONN):
            r = await _send(
                conn,
                None,
                {
                    "op": "operator_challenge",
                    "action": "approve",
                    "request_id": f"unspent-cap-{n}",
                },
            )
            if r["op"] == "ack":
                minted += 1
            else:
                break
        assert minted == _MAX_CHALLENGES_PER_CONN, (minted, _MAX_CHALLENGES_PER_CONN)
        conn.close()
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_presence_window_rejects_forgery_and_zero_config_on_warm_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forged window grants fail; setting config `0` kills warm windows LIVE.

    Also checks site `decide` acks (`site_card_verified: True`) report
    `presence_window_s: 0` while non-site `decide` reports the configured window,
    and `file-only` anchors report 0 and refuse window-signed frames.
    """
    import yaml
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec

    from local_operator.atomic_files import atomic_write_text
    from local_operator.operator.verify import WindowGrant, window_action_allowed

    rig = _WindowRig(tmp_path, monkeypatch)
    reset_operator_caps_for_tests()
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=rig.anchor)
    try:
        conn = await _dial(live.record, client="attach")

        # Non-site decide vs site decide ack window negotiation.
        non_site = await _challenge_ack(conn, action="decide", request_id="a-2#q1#approve")
        assert non_site["presence_window_s"] == 900
        site_target = "a-1#site:v1:" + "ab" * 32 + "#approve"
        from local_operator.session.runtime.server import (
            _is_site_decide_target as _site_decide_fn,
        )

        assert not window_action_allowed("decide", site_target)
        assert _site_decide_fn(site_target) is True
        site_ack = await _challenge_ack(
            conn, action="decide", request_id=site_target, site_card_verified=True
        )
        assert site_ack["presence_window_s"] == 0, site_ack
        # Server helper also returns 0 for answer and non-SE anchors.
        assert live.runtime._presence_window_s("answer", "q1", rig.anchor) == 0
        assert (
            live.runtime._presence_window_s(
                "approve", "c1", rig.anchor.__class__(**{**rig.anchor.__dict__, "presence": False})
            )
            == 0
        )

        # Forge a window grant signed by an ATTACKER key (not the anchor key).
        attacker = ec.generate_private_key(ec.SECP256R1())
        now = int(time.time())
        forged_grant = WindowGrant(
            anchor_key_id=rig.grant.anchor_key_id,
            spki=rig.window_spki,
            issued_at=now,
            not_after=now + 900,
        )
        forged_sig = attacker.sign(forged_grant.payload(), ec.ECDSA(hashes.SHA256()))
        forged_token = forged_grant.encode(signature=forged_sig)

        parked = await _park_a_card(live.handle)
        pending = live.handle._fold.projection.pending
        assert pending is not None
        req_id = pending.request_id
        ack = await _challenge_ack(conn, action="approve", request_id=req_id)
        good_fields = rig.fields_for(
            action="approve",
            request_id=req_id,
            challenge=ack["challenge"],
            session_id=live.record.session_id,
        )
        bad_reply = await _send(
            conn,
            None,
            {
                "op": "approval_answer",
                "request_id": req_id,
                "approved": True,
                **{**good_fields, "operator_window_cert": forged_token},
            },
        )
        assert bad_reply["op"] == "error", bad_reply
        assert bad_reply.get("error_code") == "operator_authority_required"
        assert not parked.done(), "a forged window cert resolved the card"

        # Config `0` on the LIVE runtime: previous ack was 900; after write, ack
        # becomes 0 AND a window-cert signature on a fresh challenge is refused.
        config_file = Path(config_dir()) / "config.yml"
        raw_cfg = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
        values = dict(raw_cfg.get("values") or {})
        values["operator"] = {"presence_window_s": 0}
        raw_cfg["values"] = values
        atomic_write_text(config_file, yaml.safe_dump(raw_cfg, sort_keys=False), mode=0o600)

        ack_off = await _challenge_ack(conn, action="approve", request_id=req_id)
        assert ack_off["presence_window_s"] == 0, ack_off
        off_fields = rig.fields_for(
            action="approve",
            request_id=req_id,
            challenge=ack_off["challenge"],
            session_id=live.record.session_id,
        )
        off_reply = await _send(
            conn,
            None,
            {"op": "approval_answer", "request_id": req_id, "approved": True, **off_fields},
        )
        assert off_reply["op"] == "error", off_reply
        assert off_reply.get("error_code") == "operator_authority_required"
        assert not parked.done(), "window cert was honoured after config 0"

        # Tightening back to non-zero restores ack negotiation (sanity on rig).
        values["operator"] = {"presence_window_s": 120}
        raw_cfg["values"] = values
        atomic_write_text(config_file, yaml.safe_dump(raw_cfg, sort_keys=False), mode=0o600)
        ack_120 = await _challenge_ack(conn, action="approve", request_id=req_id)
        assert ack_120["presence_window_s"] == 120, ack_120

        await live.handle.approval_answer(req_id, False, False)
        conn.close()
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_file_only_anchor_never_negotiates_a_window_and_refuses_window_certs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    rig = _WindowRig(tmp_path, monkeypatch)
    file_anchor = replace(rig.anchor, backend="file-only", presence=False)
    reset_operator_caps_for_tests()
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=file_anchor)
    try:
        conn = await _dial(live.record, client="attach")
        parked = await _park_a_card(live.handle)
        pending = live.handle._fold.projection.pending
        assert pending is not None
        req_id = pending.request_id
        ack = await _challenge_ack(conn, action="approve", request_id=req_id)
        assert ack["presence_window_s"] == 0, ack
        fields = rig.fields_for(
            action="approve",
            request_id=req_id,
            challenge=ack["challenge"],
            session_id=live.record.session_id,
        )
        reply = await _send(
            conn,
            None,
            {"op": "approval_answer", "request_id": req_id, "approved": True, **fields},
        )
        assert reply["op"] == "error", reply
        assert not parked.done()
        await live.handle.approval_answer(req_id, False, False)
        conn.close()
    finally:
        await live.close(tmp_path)


# ---------------------------------------------------------------------------
# Team Bridge bridge_decide inside the warm Touch ID presence window
# ---------------------------------------------------------------------------


class _CountingMainGrantSigner:
    """Stands in for the main Touch ID key during a client `sign_challenge` cold mint.

    Only `WindowGrant` (`WINDOW_DOMAIN`) payloads may be signed by it; counting
    calls proves warm decisions ride the window key without touching the main key.
    """

    def __init__(self, private: Any, calls: list[bytes]) -> None:
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        from local_operator.operator.keychain import KeyHandle
        from local_operator.operator.verify import WINDOW_DOMAIN, key_id_for

        self._private = private
        self._calls = calls
        self._domain = WINDOW_DOMAIN
        spki = private.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
        self.handle = KeyHandle(
            backend="secure-enclave",
            key_id=key_id_for(spki),
            spki=spki,
            presence=True,
        )

    def sign(self, message: bytes, *, timeout: float | None = None) -> bytes:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec

        assert message.startswith(self._domain), "main key asked to sign non-grant bytes"
        self._calls.append(message)
        return self._private.sign(message, ec.ECDSA(hashes.SHA256()))

    def close(self) -> None:
        return None


class _WindowKeySigner:
    def __init__(self, private: Any, spki: bytes) -> None:
        from local_operator.operator.keychain import KeyHandle
        from local_operator.operator.verify import key_id_for

        self._private = private
        self.handle = KeyHandle(
            backend="secure-enclave",
            key_id=key_id_for(spki),
            spki=spki,
            presence=False,
        )

    def sign(self, message: bytes, *, timeout: float | None = None) -> bytes:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec

        return self._private.sign(message, ec.ECDSA(hashes.SHA256()))

    def close(self) -> None:
        return None


def _wire_client_window_signer(rig: _WindowRig, monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    """Point `sign_challenge` at this rig's in-memory keys and return `main_calls`."""
    from local_operator.operator import keychain as keychain_mod
    from local_operator.operator import sign as sign_mod

    main_calls: list[bytes] = []

    def fake_load_signer(*, config_root: Path, backend_name: str | None = None) -> Any:
        return _CountingMainGrantSigner(rig.main_priv, main_calls)

    def fake_ensure_window_key() -> Any:
        return keychain_mod.KeyHandle(
            backend="secure-enclave",
            key_id=rig.window_key_id,
            spki=rig.window_spki,
            presence=False,
        )

    def fake_window_signer(spki: bytes) -> Any:
        assert spki == rig.window_spki
        return _WindowKeySigner(rig.window_priv, rig.window_spki)

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sign_mod, "load_signer", fake_load_signer)
    monkeypatch.setattr(sign_mod, "_ensure_window_key", fake_ensure_window_key)
    monkeypatch.setattr(sign_mod, "_window_signer", fake_window_signer)
    return main_calls


def _client_window_fields(
    *,
    signed: Any,
) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "operator_sig": signed.sig,
        "operator_key_id": signed.key_id,
    }
    if signed.window_cert:
        fields["operator_window_cert"] = signed.window_cert
    return fields


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl window lock is POSIX")
@pytest.mark.asyncio
async def test_team_bridge_decide_rides_warm_touch_id_window_and_is_not_transferable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-site Team Bridge `approve`/`deny` decisions ride one warm window grant.

    Ground truth verified on this tree:
    - `harness/approval.py:780-790` (`signature_target`) maps `bridge_decide` to
      `("decide", f"{ask_id}#{question_id}#{word}")`; `verify.window_action_allowed`
      returns True for non-site `decide` (`not is_site_decide_target`).
    - `server.py:11262-11273` dispatches `bridge_decide` to `h.bridge_decide` (not
      `site_decide`); `session.py:21136` (`Session.bridge_decide`) never calls
      `bridge_decide_grant_proof` (only `site_decide` at `session.py:20866` does, at
      20942), and non-site bridge POST consumes `consume_bridge_decide_grant`
      (`session.py:19383`).

    Proves over a real loopback socket:
    - `operator_challenge` for both `decide` targets reports `presence_window_s == 900`;
    - card A `approve` and card B `deny` are admitted via `operator_window_cert`
      frames while the main-key signer is called exactly ONCE (cold grant mint);
    - non-site window admission excludes `operator_window_cert` from the proof
      forwarded into `mint_bridge_decide_grant` (`server.py` guard);
    - a signature for `askA#msgA#approve` is refused (`operator_authority_required`,
      `signature_verdict` False) on `askA#msgA#deny` and `askB#msgB#approve`, and
      neither ask/card is decided.
    """
    from local_operator.harness import approval as approval_mod
    from local_operator.harness.approval import reset_bridge_decide_grants_for_tests
    from local_operator.operator import sign as sign_mod
    from local_operator.operator.verify import signature_verdict, signed_message

    rig = _WindowRig(tmp_path, monkeypatch)
    main_calls = _wire_client_window_signer(rig, monkeypatch)
    decisions: list[tuple[str, str, str]] = []
    mint_calls: list[dict[str, Any]] = []
    real_mint = approval_mod.mint_bridge_decide_grant

    def spy_mint(*args: Any, **kwargs: Any) -> Any:
        mint_calls.append(dict(kwargs))
        return real_mint(*args, **kwargs)

    async def fake_bridge_decide(self: Any, ask_id: str, question_id: str, word: str) -> str:
        decisions.append((ask_id, question_id, word))
        return "bridge decision recorded"

    monkeypatch.setattr(approval_mod, "mint_bridge_decide_grant", spy_mint)
    reset_operator_caps_for_tests()
    reset_bridge_decide_grants_for_tests()
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=rig.anchor)
    monkeypatch.setattr(type(live.handle), "bridge_decide", fake_bridge_decide, raising=False)
    conn = None
    try:
        conn = await _dial(live.record, client="attach")
        session_id = str(live.record.session_id)

        # 1. Card A approve, then card B deny — both ride the warm window.
        card_a = ("ask-bridge-A", "msgA")
        ack_a = await _challenge_ack(
            conn, action="decide", request_id=f"{card_a[0]}#{card_a[1]}#approve"
        )
        assert ack_a["presence_window_s"] == 900, ack_a
        signed_a = sign_mod.sign_challenge(
            challenge=ack_a["challenge"],
            purpose="decide",
            config_root=tmp_path,
            session_id=session_id,
            request_id=f"{card_a[0]}#{card_a[1]}#approve",
            backend_name="secure-enclave",
            window_s=ack_a["presence_window_s"],
        )
        assert signed_a.window_cert, "cold decide must mint an operator_window_cert"
        assert (
            signature_verdict(
                action="decide",
                session_id=session_id,
                request_id=f"{card_a[0]}#{card_a[1]}#approve",
                challenge=ack_a["challenge"],
                signature_hex=signed_a.sig,
                operator_spki=rig.main_spki,
                operator_key_id=signed_a.key_id,
                operator_cert=None,
                device_spki=None,
                now=int(time.time()),
                window_cert=signed_a.window_cert,
                window_s=900,
                anchor_backend="secure-enclave",
            )
            is True
        )
        reply_a = await _send(
            conn,
            None,
            {
                "op": "bridge_decide",
                "ask_id": card_a[0],
                "question_id": card_a[1],
                "word": "approve",
                **_client_window_fields(signed=signed_a),
            },
        )
        assert reply_a["op"] == "ack", reply_a
        assert decisions == [(card_a[0], card_a[1], "approve")], decisions
        assert (
            mint_calls and mint_calls[-1]["proof"] is None
        ), "operator_window_cert must be excluded from forwarded operator proof"

        card_b = ("ask-bridge-B", "msgB")
        ack_b = await _challenge_ack(
            conn, action="decide", request_id=f"{card_b[0]}#{card_b[1]}#deny"
        )
        assert ack_b["presence_window_s"] == 900, ack_b
        signed_b = sign_mod.sign_challenge(
            challenge=ack_b["challenge"],
            purpose="decide",
            config_root=tmp_path,
            session_id=session_id,
            request_id=f"{card_b[0]}#{card_b[1]}#deny",
            backend_name="secure-enclave",
            window_s=ack_b["presence_window_s"],
        )
        assert signed_b.window_cert == signed_a.window_cert, "warm grant was re-minted"
        reply_b = await _send(
            conn,
            None,
            {
                "op": "bridge_decide",
                "ask_id": card_b[0],
                "question_id": card_b[1],
                "word": "deny",
                **_client_window_fields(signed=signed_b),
            },
        )
        assert reply_b["op"] == "ack", reply_b
        assert decisions == [
            (card_a[0], card_a[1], "approve"),
            (card_b[0], card_b[1], "deny"),
        ], decisions
        assert len(main_calls) == 1, f"expected 1 main-key mint, got {len(main_calls)}"

        # 2. Non-transferability: signature for `ask-xfer-src#msgA#approve` cannot
        # decide `ask-xfer-src#msgA#deny` (same ask, different word) or
        # `ask-xfer-other#msgB#approve` (different card) inside the warm window.
        src_ask, src_q = "ask-xfer-src", "msgA"
        src_ack = await _challenge_ack(
            conn, action="decide", request_id=f"{src_ask}#{src_q}#approve"
        )
        src_sig = sign_mod.sign_challenge(
            challenge=src_ack["challenge"],
            purpose="decide",
            config_root=tmp_path,
            session_id=session_id,
            request_id=f"{src_ask}#{src_q}#approve",
            backend_name="secure-enclave",
            window_s=src_ack["presence_window_s"],
        )
        for other_ask, other_q, other_word in (
            (src_ask, src_q, "deny"),
            ("ask-xfer-other", "msgB", "approve"),
        ):
            other_target = f"{other_ask}#{other_q}#{other_word}"
            # Direct verifier verdict on the mismatched target is False.
            assert (
                signature_verdict(
                    action="decide",
                    session_id=session_id,
                    request_id=other_target,
                    challenge=src_ack["challenge"],
                    signature_hex=src_sig.sig,
                    operator_spki=rig.main_spki,
                    operator_key_id=src_sig.key_id,
                    operator_cert=None,
                    device_spki=None,
                    now=int(time.time()),
                    window_cert=src_sig.window_cert,
                    window_s=900,
                    anchor_backend="secure-enclave",
                )
                is False
            )
            # Present on the wire against a LIVE challenge for the other target.
            dst_ack = await _challenge_ack(conn, action="decide", request_id=other_target)
            assert dst_ack["presence_window_s"] == 900, dst_ack
            bad_reply = await _send(
                conn,
                None,
                {
                    "op": "bridge_decide",
                    "ask_id": other_ask,
                    "question_id": other_q,
                    "word": other_word,
                    "operator_sig": src_sig.sig,
                    "operator_key_id": src_sig.key_id,
                    "operator_window_cert": src_sig.window_cert,
                },
            )
            assert bad_reply["op"] == "error", bad_reply
            assert bad_reply.get("error_code") == "operator_authority_required", bad_reply
            assert all(
                d[0] != other_ask for d in decisions
            ), f"undecided card {other_ask} was decided by a cross-target signature"

        # Also refuse when NO challenge exists for the mismatched word.
        no_ch = await _send(
            conn,
            None,
            {
                "op": "bridge_decide",
                "ask_id": card_a[0],
                "question_id": card_a[1] + "-unasked",
                "word": "deny",
                **_client_window_fields(signed=signed_a),
            },
        )
        assert no_ch["op"] == "error", no_ch
        assert no_ch.get("error_code") == "operator_authority_required", no_ch
        assert len(main_calls) == 1, "refusals or warm reuse touched the main key"
        # Sanity: signed_message domain framing is distinct per word.
        assert signed_message(
            action="decide", session_id=session_id, request_id="a#b#approve", challenge="00" * 32
        ) != signed_message(
            action="decide", session_id=session_id, request_id="a#b#deny", challenge="00" * 32
        )
        conn.close()
    finally:
        if conn is not None:
            conn.close()
        await live.close(tmp_path)
        reset_bridge_decide_grants_for_tests()


@pytest.mark.asyncio
async def test_site_bridge_decide_keeps_main_key_proof_and_zero_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`site:v1:` `bridge_decide` keeps `presence_window_s == 0` and forwards main-key proof.

    While a non-site window-admitted `bridge_decide` excludes `operator_window_cert`
    from `mint_bridge_decide_grant`'s `proof` (asserted above), a main-key `site:v1:`
    decision signed over its challenge still lands in `proof` for the extension.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec

    from local_operator.harness import approval as approval_mod
    from local_operator.harness.approval import reset_bridge_decide_grants_for_tests
    from local_operator.operator.verify import key_id_for, signed_message

    rig = _WindowRig(tmp_path, monkeypatch)
    mint_calls: list[dict[str, Any]] = []
    real_mint = approval_mod.mint_bridge_decide_grant

    def spy_mint(*args: Any, **kwargs: Any) -> Any:
        mint_calls.append(dict(kwargs))
        return real_mint(*args, **kwargs)

    async def fake_bridge_decide(self: Any, ask_id: str, question_id: str, word: str) -> str:
        return "site decision recorded"

    monkeypatch.setattr(approval_mod, "mint_bridge_decide_grant", spy_mint)
    reset_operator_caps_for_tests()
    reset_bridge_decide_grants_for_tests()
    live = await _serve(tmp_path, operator_cap=mint_operator_cap(), operator_anchor=rig.anchor)
    monkeypatch.setattr(type(live.handle), "bridge_decide", fake_bridge_decide, raising=False)
    conn = None
    try:
        conn = await _dial(live.record, client="attach")
        ask_id = "ask-site-window"
        question_id = "site:v1:" + "cd" * 32
        target = f"{ask_id}#{question_id}#approve"
        ack = await _challenge_ack(
            conn, action="decide", request_id=target, site_card_verified=True
        )
        assert ack["presence_window_s"] == 0, ack

        message = signed_message(
            action="decide",
            session_id=str(live.record.session_id),
            request_id=target,
            challenge=ack["challenge"],
        )
        sig = rig.main_priv.sign(message, ec.ECDSA(hashes.SHA256()))
        reply = await _send(
            conn,
            None,
            {
                "op": "bridge_decide",
                "ask_id": ask_id,
                "question_id": question_id,
                "word": "approve",
                "operator_sig": sig.hex(),
                "operator_key_id": key_id_for(rig.main_spki),
            },
        )
        assert reply["op"] == "ack", reply
        assert mint_calls, "admitted site bridge_decide must mint a decision grant"
        proof = mint_calls[-1]["proof"]
        assert proof is not None, "main-key site operator_sig proof must be forwarded"
        assert proof["operator_sig"] == sig.hex(), proof
        assert proof["operator_key_id"] == key_id_for(rig.main_spki), proof
        assert proof["challenge"] == ack["challenge"], proof
        assert "operator_window_cert" not in proof, proof
        conn.close()
    finally:
        if conn is not None:
            conn.close()
        await live.close(tmp_path)
        reset_bridge_decide_grants_for_tests()
