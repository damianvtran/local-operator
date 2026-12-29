"""Verified operator chat answers: a typed local chat message settles an open ask.

Incident a-6159 (2026-12-29): the operator answered an open ask by typing in the
desktop conversation while the card was open.  ``ask_withdraw(answered_in_chat)``
recorded the model's retelling of that message as ``chat``; the runtime reported
an unproven surface and the agent re-asked on a signed card.

THE RULE UNDER TEST (``asks/surfaces.chat_answer_surface`` plus the server's
``_operator_chat_surface`` / ``_attested_operator_chat``): an agent-recorded chat
answer is the operator's own word ONLY when every fact below holds, and ``chat``
(never consent) otherwise:

* the prompt/steer frame carrying the operator's message either PROVED the
  runtime's in-memory operator capability on a LOCAL ``desktop``/``tui`` attach
  connection, or carried text a single-use signed-app attestation
  (``operator_message_attest`` on the attest socket) names by its sha256;
* the ask was minted by THIS runtime process (Part C, ``minted_here``);
* the operator's message did not predate the ask (``created_at <= at_ms``);
* the words the model records are the operator's own message text verbatim.

Everything else -- an unproved local dial (the incident's own log line:
``proved=False``), a relayed/remote frame, the phone daemon, a model paraphrase,
an inherited ask, an old message -- stays ``chat``, which no consent reader
trusts.
"""

from __future__ import annotations

import asyncio
import json
import time
import types
from pathlib import Path
from typing import Any

import pytest

from local_operator.asks import app_attest, store, surfaces
from local_operator.asks.app_attest import (
    AttestationTable,
    AttestService,
    Verdict,
    message_digest,
)
from local_operator.asks.queue import AskQueue, _secret_not_provided
from local_operator.harness.approval import (
    ASK_ANSWER_OPS,
    OPERATOR_CHAT_OPS,
    mint_operator_cap,
)
from local_operator.session.runtime.server import (
    RuntimeServer,
    _ConnectionAuthority,
    _note_operator_chat,
    _operator_chat_surface,
)
from local_operator.session.session import Session


def _authority(**overrides: Any) -> _ConnectionAuthority:
    base: dict[str, Any] = {
        "locality": "local",
        "kind": "attach",
        "operator_proved": True,
        "input_surface": "desktop",
    }
    base.update(overrides)
    return _ConnectionAuthority(**base)


# -- the surface rule ---------------------------------------------------------


@pytest.mark.parametrize("surface", ["desktop", "tui"])
def test_a_verified_local_chat_answer_takes_the_connection_surface(surface: str) -> None:
    assert (
        surfaces.chat_answer_surface(verified_surface=surface, minted=True, quoted=True) == surface
    )


@pytest.mark.parametrize(
    "verified_surface,minted,quoted",
    [
        ("", True, True),  # no proved local message (the incident's dial)
        ("desktop", False, True),  # Part C: an ask inherited from another runtime
        ("desktop", True, False),  # the model paraphrased or invented the words
        ("remote", True, True),  # a relayed/remote connection
        ("mobile", True, True),  # the phone daemon
        ("phone", True, True),
        ("unknown", True, True),
        ("mirror", True, True),
        ("unverified", True, True),
        ("terminal", True, True),  # never produced on the verified chat path (R1-4)
    ],
)
def test_every_other_chat_answer_stays_chat(
    verified_surface: str, minted: bool, quoted: bool
) -> None:
    assert (
        surfaces.chat_answer_surface(
            verified_surface=verified_surface, minted=minted, quoted=quoted
        )
        == surfaces.CHAT
    )


def test_chat_is_fail_closed_in_the_weakest_surface_lattice() -> None:
    # Never delete consent, never private-Hub consent.
    assert surfaces.CHAT not in surfaces.GUARD_TRUSTED_SURFACES
    assert surfaces.CHAT not in surfaces.HUB_CONSENT_SURFACES
    # An unverified chat answer makes any combination untrusted: chat + desktop
    # must never read as the proved desktop write around it.
    combined = surfaces.weakest_surface(surfaces.CHAT, "desktop")
    assert surfaces.consent_bearing(combined) is False
    # An empty combination is unverified, as before.
    assert surfaces.weakest_surface() == surfaces.UNVERIFIED


# -- proof-bearing surfaces ---------------------------------------------------


def test_an_app_signature_answer_is_a_proven_surface_that_persists_its_proof() -> None:
    from local_operator.asks import queue as queue_module

    proven = surfaces.ProvenSurface("desktop", "app-signature")
    record = queue_module.by_record(proven)
    assert record == {"surface": "desktop", "proof": "app-signature"}
    assert isinstance(proven, str) and proven == "desktop"


# -- the server's connection verdict ------------------------------------------


def test_a_proved_local_desktop_attach_is_a_verified_operator_chat() -> None:
    assert _operator_chat_surface(_authority()) == "desktop"
    assert _operator_chat_surface(_authority(input_surface="tui")) == "tui"


@pytest.mark.parametrize(
    "overrides",
    [
        {"operator_proved": False},  # local dial without the proof (incident a-6159)
        {"locality": "remote"},  # relayed / mesh / peer
        {"kind": "daemon", "input_surface": "mobile"},  # the phone daemon
        {"input_surface": "mobile"},  # a declared mobile origin on an attach
        {"input_surface": "remote"},
        {"input_surface": "unknown"},
        {"kind": ""},  # no connection at all (a direct dispatch)
    ],
)
def test_every_untrusted_connection_verifies_no_operator_chat(
    overrides: dict[str, Any],
) -> None:
    assert _operator_chat_surface(_authority(**overrides)) == ""


def test_the_chat_ops_are_their_own_label_only_set() -> None:
    # The ask answers and the operator's chat are separate sets: the chat ops
    # are NOT authority-increasing and never appear in ASK_ANSWER_OPS.
    assert OPERATOR_CHAT_OPS == frozenset({"prompt", "steer"})
    assert not (OPERATOR_CHAT_OPS & ASK_ANSWER_OPS)


def test_note_operator_chat_passes_the_verdict_and_clears_on_unproved() -> None:
    notes: list[tuple[str, str, str]] = []

    class _Handle:
        def note_operator_chat(self, text: str, surface: str, proof: str = "") -> None:
            notes.append((text, surface, proof))

    handle = _Handle()
    _note_operator_chat(handle, "Switch to C", _authority())
    assert notes[-1] == ("Switch to C", "desktop", "")
    # An unproved message (a relayed prompt, the phone) clears the record.
    _note_operator_chat(handle, "hi", _authority(operator_proved=False))
    assert notes[-1] == ("hi", "", "")
    # A reduced handle without the probe is told nothing and costs nothing.
    _note_operator_chat(object(), "x", _authority())


# -- the REAL dispatch: a valid in-memory operator-capability proof ----------

from local_operator.harness.approval import request_proof  # noqa: E402
from tests.unit.session.runtime.test_ask_answer_surface_stamp import (  # noqa: E402, F401
    _bare_server,
    _conn,
)


@pytest.mark.asyncio
async def test_a_real_operator_cap_proof_on_prompt_marks_the_authority() -> None:
    """``_dispatch_with_authority`` weighs the proof on prompt/steer too, with
    a REAL ``request_proof`` HMAC (and refuses every other shape)."""
    cap = mint_operator_cap()
    server = _bare_server(cap)
    seen: list[_ConnectionAuthority] = []

    async def capture(op: str, frame: dict[str, Any], authority: Any = None) -> str:
        seen.append(authority)
        return "ok"

    server._dispatch = capture  # type: ignore[method-assign]
    conn = _conn()  # kind="attach", surface="desktop"
    good = request_proof(cap, client_nonce=conn.operator_nonce, server_salt=conn.operator_salt)
    other = _conn()
    replayed = request_proof(
        cap, client_nonce=other.operator_nonce, server_salt=other.operator_salt
    )
    forged = request_proof(
        mint_operator_cap(), client_nonce=conn.operator_nonce, server_salt=conn.operator_salt
    )
    frame = {"op": "prompt", "text": "Switch to C", "command_id": "c-1"}
    await server._dispatch_with_authority("prompt", {**frame, "operator_cap": good}, conn)
    await server._dispatch_with_authority("prompt", frame, conn)
    await server._dispatch_with_authority("prompt", {**frame, "operator_cap": replayed}, conn)
    await server._dispatch_with_authority("prompt", {**frame, "operator_cap": forged}, conn)
    await server._dispatch_with_authority(
        "steer", {"op": "steer", **frame, "operator_cap": good}, conn
    )
    # Other ops stay unproved (a proof on "ping" marks nothing).
    await server._dispatch_with_authority("ping", {"op": "ping", "operator_cap": good}, conn)
    assert [a.operator_proved for a in seen] == [True, False, False, False, True, False]
    assert seen[0].input_surface == "desktop" and seen[0].kind == "attach"
    assert seen[4].input_surface == "desktop"


@pytest.mark.asyncio
async def test_a_proved_prompt_notes_the_verified_surface_through_real_dispatch() -> None:
    notes: list[tuple[str, str, str]] = []

    class _Handle:
        def note_operator_chat(self, text: str, surface: str, proof: str = "") -> None:
            notes.append((text, surface, proof))

        async def prompt(self, text: str, **fields: Any) -> str:
            return "admitted"

    server: Any = types.SimpleNamespace(_handle=_Handle())
    frame = {"op": "prompt", "text": "Switch to C — new related parties at normal screening price"}
    out = await RuntimeServer._dispatch(server, "prompt", frame, _authority())
    assert out == "admitted"
    assert notes[-1] == (
        "Switch to C — new related parties at normal screening price",
        "desktop",
        "",
    )
    # The incident's own frame: the desktop backend dialled without the proof.
    await RuntimeServer._dispatch(server, "prompt", frame, _authority(operator_proved=False))
    assert notes[-1][1:] == ("", "")
    # A relayed prompt on a proved (relaying) runtime never marks the operator.
    await RuntimeServer._dispatch(server, "prompt", frame, _authority(locality="remote"))
    assert notes[-1][1:] == ("", "")


# -- signed-app attestation of the operator's chat text ----------------------


class _OkVerifier:
    def verify(self, token: bytes) -> Verdict:
        return Verdict(True, "ok", 4242)


def _ok_service(session_id: str = "s1") -> AttestService:
    return AttestService(session_id, verifier=_OkVerifier(), token_of=lambda _sock: b"tok")


@pytest.mark.asyncio
async def test_the_message_attest_frame_records_a_single_use_request_bound_row() -> None:
    service = _ok_service("sess-1")
    text = "Switch to C — new related parties at normal screening price"
    digest = message_digest(text)
    assert len(digest) == 64 and digest == digest.lower()
    frame = {
        "op": "operator_message_attest",
        "session_id": "sess-1",
        "request_id": "11111111-1111-4111-8111-111111111111",
        "text_sha256": digest,
    }
    reply = await service._frame_inner(b"tok", json.dumps(frame).encode())
    assert reply == {"ok": True}
    table = service.table
    # The row is keyed by (session_id, request_id, "message") and carries the digest.
    assert ("sess-1", "11111111-1111-4111-8111-111111111111", app_attest.MESSAGE_ACT) in table._rows
    # Single-use: the first prompt frame carrying both spends it, the second nothing.
    assert table.consume_message("sess-1", "11111111-1111-4111-8111-111111111111", digest) is True
    assert table.consume_message("sess-1", "11111111-1111-4111-8111-111111111111", digest) is False
    # A wrong digest or a wrong request_id each consume NOTHING of a fresh row.
    await service._frame_inner(b"tok", json.dumps(frame).encode())
    assert (
        table.consume_message(
            "sess-1", "11111111-1111-4111-8111-111111111111", message_digest("other")
        )
        is False
    )
    assert table.consume_message("sess-1", "22222222-2222-4222-8222-222222222222", digest) is False
    assert table.consume_message("sess-2", "11111111-1111-4111-8111-111111111111", digest) is False
    assert table.consume_message("sess-1", "11111111-1111-4111-8111-111111111111", digest) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame,reason",
    [
        (
            {
                "op": "operator_message_attest",
                "session_id": "other",
                "request_id": "11111111-1111-4111-8111-111111111111",
                "text_sha256": "0" * 64,
            },
            "wrong-session",
        ),
        (
            {
                "op": "operator_message_attest",
                "session_id": "sess-1",
                "request_id": "11111111-1111-4111-8111-111111111111",
                "text_sha256": "Z" * 64,
            },
            "bad-frame",
        ),
        (
            {
                "op": "operator_message_attest",
                "session_id": "sess-1",
                "request_id": "11111111-1111-4111-8111-111111111111",
                "text_sha256": "0" * 63,
            },
            "bad-frame",
        ),
        (
            {
                "op": "operator_message_attest",
                "session_id": "sess-1",
                "request_id": "11111111-1111-4111-8111-111111111111",
                "text_sha256": "A" * 64,
            },
            "bad-frame",
        ),
        (
            {
                "op": "operator_message_attest",
                "session_id": "sess-1",
                "request_id": "11111111-1111-4111-8111-111111111111",
            },
            "bad-frame",
        ),
        (
            {"op": "operator_message_attest", "session_id": "sess-1", "text_sha256": "0" * 64},
            "bad-frame",
        ),  # request_id missing
        (
            {
                "op": "operator_message_attest",
                "session_id": "sess-1",
                "request_id": "",
                "text_sha256": "0" * 64,
            },
            "bad-frame",
        ),
        (
            {
                "op": "operator_message_attest",
                "session_id": "sess-1",
                "request_id": "   ",
                "text_sha256": "0" * 64,
            },
            "bad-frame",
        ),
        (
            {
                "op": "operator_message_attest",
                "session_id": "sess-1",
                "request_id": 42,
                "text_sha256": "0" * 64,
            },
            "bad-frame",
        ),
        (
            {
                "op": "operator_message_attest",
                "session_id": "sess-1",
                "request_id": "r" * 129,
                "text_sha256": "0" * 64,
            },
            "bad-frame",
        ),
        (
            {"op": "something_else", "session_id": "sess-1", "text_sha256": "0" * 64},
            "bad-op",
        ),
    ],
)
async def test_the_message_attest_frame_refuses_every_bad_shape(
    frame: dict[str, Any], reason: str
) -> None:
    service = _ok_service("sess-1")
    reply = await service._frame_inner(b"tok", json.dumps(frame).encode())
    assert reply == {"ok": False, "reason": reason}
    assert service.table._rows == {}


@pytest.mark.asyncio
async def test_the_ask_attest_contract_is_byte_identical_alongside_it() -> None:
    service = _ok_service("sess-1")
    frame = {
        "op": "ask_attest",
        "session_id": "sess-1",
        "ask_id": "a-1",
        "act": "respond",
        "answers": {"q1": ["Yes"]},
        "images": [],
    }
    reply = await service._frame_inner(b"tok", json.dumps(frame).encode())
    assert reply == {"ok": True}
    assert service.table.consume("sess-1", "a-1", "respond", {"q1": ["Yes"]}, []) is True
    assert service.table.consume("sess-1", "a-1", "respond", {"q1": ["Yes"]}, []) is False


def test_a_message_attestation_expires_after_its_ttl() -> None:
    now = [1000.0]
    table = AttestationTable(clock=lambda: now[0], ttl_s=30.0)
    digest = message_digest("yes")
    table.record(
        "s1",
        "11111111-1111-4111-8111-111111111111",
        app_attest.MESSAGE_ACT,
        {app_attest.MESSAGE_DIGEST_KEY: [digest]},
        [],
    )
    now[0] += 31.0
    assert table.consume_message("s1", "11111111-1111-4111-8111-111111111111", digest) is False
    assert table._rows == {}


@pytest.mark.asyncio
async def test_real_dispatch_consumes_the_message_attestation_for_a_local_attach() -> None:
    table = AttestationTable()
    text = "I approve C"
    digest = message_digest(text)
    table.record(
        "s1",
        "11111111-1111-4111-8111-111111111111",
        app_attest.MESSAGE_ACT,
        {app_attest.MESSAGE_DIGEST_KEY: [digest]},
        [],
    )
    notes: list[tuple[str, str, str]] = []

    class _Handle:
        def note_operator_chat(self, text: str, surface: str, proof: str = "") -> None:
            notes.append((text, surface, proof))

        async def prompt(self, text: str, **fields: Any) -> str:
            return "admitted"

    server: Any = types.SimpleNamespace(
        _handle=_Handle(), _attest=types.SimpleNamespace(session_id="s1", table=table)
    )
    await RuntimeServer._dispatch(
        server,
        "prompt",
        {"op": "prompt", "text": text, "command_id": "11111111-1111-4111-8111-111111111111"},
        _authority(operator_proved=False),
    )
    assert notes[-1] == (text, "desktop", "app-signature")
    # Single-use: a second identical prompt (same request_id) is no longer attested.
    await RuntimeServer._dispatch(
        server,
        "prompt",
        {"op": "prompt", "text": text, "command_id": "11111111-1111-4111-8111-111111111111"},
        _authority(operator_proved=False),
    )
    assert notes[-1] == (text, "", "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"locality": "remote"},  # relayed / mesh
        {"kind": "daemon", "input_surface": "mobile"},  # the phone daemon
        {"input_surface": "mobile"},
    ],
)
async def test_a_non_local_frame_never_consumes_or_qualifies_by_attestation(
    overrides: dict[str, Any],
) -> None:
    table = AttestationTable()
    text = "I approve C"
    digest = message_digest(text)
    table.record(
        "s1",
        "11111111-1111-4111-8111-111111111111",
        app_attest.MESSAGE_ACT,
        {app_attest.MESSAGE_DIGEST_KEY: [digest]},
        [],
    )
    notes: list[tuple[str, str, str]] = []

    class _Handle:
        def note_operator_chat(self, text: str, surface: str, proof: str = "") -> None:
            notes.append((text, surface, proof))

        async def prompt(self, text: str, **fields: Any) -> str:
            return "admitted"

    server: Any = types.SimpleNamespace(
        _handle=_Handle(), _attest=types.SimpleNamespace(session_id="s1", table=table)
    )
    await RuntimeServer._dispatch(
        server,
        "prompt",
        {"op": "prompt", "text": text, "command_id": "11111111-1111-4111-8111-111111111111"},
        _authority(operator_proved=False, **overrides),
    )
    assert notes[-1] == (text, "", "")
    # The attestation row was NOT burned by the untrusted frame.
    assert table.consume_message("s1", "11111111-1111-4111-8111-111111111111", digest) is True


# -- the agent-recorded chat answer through the Session ------------------------


class _RecordingQueue:
    """Just the members ``Session.withdraw_ask`` reads on this path."""

    def __init__(self, *, minted: bool = True, created_at: int = 1) -> None:
        self.minted = minted
        self.created_at = created_at
        self.calls: list[dict[str, Any]] = []

    def minted_here(self, ask_id: str) -> bool:
        return self.minted

    def find(self, ask_id: str, now_ms: int | None = None) -> dict[str, Any]:
        return {"ask_id": ask_id, "created_at": self.created_at}

    def withdraw(
        self,
        ask_id: str,
        *,
        reason: str,
        answers: Any = None,
        message_id: str | None = None,
        by: str = "agent",
    ) -> dict[str, Any]:
        self.calls.append({"ask_id": ask_id, "reason": reason, "answers": answers, "by": by})
        return {"ok": True, "text": "", "details": {}}


def _session(queue: Any) -> Session:
    session = object.__new__(Session)
    session._verified_operator_chat = None
    session.ask_queue = lambda: queue  # type: ignore[method-assign]
    return session


def _withdraw(session: Session, queue: Any, answers: dict[str, list[str]]) -> str:
    outcome = session.withdraw_ask("a-6159", reason="answered_in_chat", answers=answers)
    assert outcome["ok"] is True
    return str(queue.calls[-1]["by"])


def test_a_typed_desktop_chat_answer_settles_as_the_verified_desktop_surface() -> None:
    queue = _RecordingQueue()
    session = _session(queue)
    message = "Switch to C — new related parties at normal screening price; linking free"
    session.note_verified_operator_chat(message, "desktop")
    assert (
        _withdraw(
            session,
            queue,
            # The recorded cell IS the operator's whole message (whitespace
            # collapsed, casefolded) — equality, not a substring (R1-1).
            {"business-lookup-related-party-price-gap": [message.casefold()]},
        )
        == "desktop"
    )


def test_an_app_signature_answer_records_the_named_proof() -> None:
    queue = _RecordingQueue()
    session = _session(queue)
    session.note_verified_operator_chat("I approve C", "desktop", "app-signature")
    outcome = session.withdraw_ask(
        "a-6159", reason="answered_in_chat", answers={"q0": ["I approve C"]}
    )
    assert outcome["ok"] is True
    by = queue.calls[-1]["by"]
    assert str(by) == "desktop"
    assert getattr(by, "proof", "") == "app-signature"
    assert surfaces.by_record(by) == {"surface": "desktop", "proof": "app-signature"}


def test_a_message_older_than_the_ask_cannot_settle_it() -> None:
    future = int(time.time() * 1000) + 3600_000
    queue = _RecordingQueue(created_at=future)  # the ask was minted AFTER the message
    session = _session(queue)
    session.note_verified_operator_chat("yes go ahead", "desktop")
    assert _withdraw(session, queue, {"q0": ["yes go ahead"]}) == "chat"


def test_a_paraphrasing_model_falls_back_to_chat() -> None:
    queue = _RecordingQueue()
    session = _session(queue)
    session.note_verified_operator_chat("Switch to C please", "desktop")
    # The model records an answer the operator never typed.
    assert (
        _withdraw(
            session,
            queue,
            {"business-lookup-related-party-price-gap": ["B — 480 per new party"]},
        )
        == "chat"
    )


def test_an_unqualified_agent_chat_answer_stays_chat() -> None:
    queue = _RecordingQueue()
    session = _session(queue)
    # No verified operator message was ever recorded (unproved dial, or the
    # runtime never saw the chat message on a proved connection).
    assert _withdraw(session, queue, {"q0": ["yes"]}) == "chat"


def test_an_inherited_ask_cannot_be_settled_as_verified_through_chat() -> None:
    queue = _RecordingQueue(minted=False)  # Part C: minted by another runtime
    session = _session(queue)
    session.note_verified_operator_chat("yes", "desktop")
    assert _withdraw(session, queue, {"q0": ["yes"]}) == "chat"


def test_an_unproved_message_clears_the_earlier_verified_one() -> None:
    queue = _RecordingQueue()
    session = _session(queue)
    session.note_verified_operator_chat("yes go ahead", "desktop")
    # A later message arrives on an unproved/relayed connection: the record is
    # cleared, so the older verified text can no longer be quoted.
    session.note_verified_operator_chat("yes go ahead", "")
    assert _withdraw(session, queue, {"q0": ["yes go ahead"]}) == "chat"


def test_secret_cells_are_never_the_operators_consent() -> None:
    queue = _RecordingQueue()
    session = _session(queue)
    session.note_verified_operator_chat("yes go ahead", "desktop")
    # The queue pins a secret cell to the sentinel; it is skipped by the quote
    # test so the operator's own words for the open question still count.
    answers = {"secret-key": [_secret_not_provided()], "q1": ["yes go ahead"]}
    assert _withdraw(session, queue, answers) == "desktop"
    # A record made of ONLY the sentinel is not the operator's word.
    assert _withdraw(session, queue, {"secret-key": [_secret_not_provided()]}) == "chat"


def test_moot_keeps_its_own_withdraw_row() -> None:
    queue = _RecordingQueue()
    session = _session(queue)
    session._disposed = True  # the moot row's display-only transcript write is not under test
    session.note_verified_operator_chat("never mind", "desktop")
    outcome = session.withdraw_ask("a-6159", reason="moot")
    assert outcome["ok"] is True
    assert queue.calls[-1]["by"] == "agent"  # untouched: the queue writes withdrawn


# -- end to end: dispatch -> note -> session.withdraw_ask -> real AskQueue ----

from tests.unit.asks.test_queue import FakeSession, _queue  # noqa: E402


@pytest.mark.asyncio
async def test_attested_chat_message_settles_through_the_real_queue_with_proof(
    tmp_path: Path,
) -> None:
    """The whole path, no fakes in the settlement: a real ``RuntimeServer._dispatch``
    prompt frame carrying an attested chat text notes the session, and
    ``Session.withdraw_ask`` writes ``answered_by = {surface: desktop, proof:
    app-signature}`` through the real ``AskQueue.withdraw``."""
    queue: AskQueue = _queue(tmp_path, FakeSession())
    ask_id = str(
        queue.enqueue([{"id": "q0", "question": "Which? (0)", "options": []}], None)["details"][
            "ask_id"
        ]
    )
    text = "I approve C"
    digest = message_digest(text)
    table = AttestationTable()
    table.record(
        "s1",
        "11111111-1111-4111-8111-111111111111",
        app_attest.MESSAGE_ACT,
        {app_attest.MESSAGE_DIGEST_KEY: [digest]},
        [],
    )

    session = object.__new__(Session)
    session._verified_operator_chat = None
    session.ask_queue = lambda: queue  # type: ignore[method-assign]

    class _Handle:
        def note_operator_chat(self, text: str, surface: str, proof: str = "") -> None:
            session.note_verified_operator_chat(text, surface, proof)

        async def prompt(self, text: str, **fields: Any) -> str:
            return "admitted"

    server: Any = types.SimpleNamespace(
        _handle=_Handle(), _attest=types.SimpleNamespace(session_id="s1", table=table)
    )
    await RuntimeServer._dispatch(
        server,
        "prompt",
        {"op": "prompt", "text": text, "command_id": "11111111-1111-4111-8111-111111111111"},
        _authority(operator_proved=False),
    )
    outcome = session.withdraw_ask(ask_id, reason="answered_in_chat", answers={"q0": [text]})
    assert outcome["ok"] is True, outcome
    record = queue.find(ask_id)
    assert record is not None and record["answered_by"] == {
        "surface": "desktop",
        "proof": "app-signature",
    }
    assert record["status"] == store.STATUS_ANSWERED
    # The same real queue with NO verified operator message stays chat.
    ask_two = str(
        queue.enqueue([{"id": "q0", "question": "Which? (0)", "options": []}], None)["details"][
            "ask_id"
        ]
    )
    session.note_verified_operator_chat("unrelated text", "")  # clears the record
    outcome = session.withdraw_ask(ask_two, reason="answered_in_chat", answers={"q0": [text]})
    assert outcome["ok"] is True, outcome
    record = queue.find(ask_two)
    assert record is not None and record["answered_by"] == {"surface": "chat"}


@pytest.mark.asyncio
async def test_the_attach_client_presents_the_proof_on_prompt_only_when_opted_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A local operator surface that holds the capability presents it on the
    prompt/steer frame via the per-call ``operator_message`` opt-in; a caller
    that does not opt in (the phone daemon, a relayed path) presents nothing."""
    from local_operator.harness.approval import operator_nonce, request_proof
    from local_operator.mobile.attach_client import AttachClient

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    class _Writer:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []

        def write(self, data: bytes) -> None:
            self.sent.append(json.loads(data))

        async def drain(self) -> None:
            return None

    cap = mint_operator_cap()
    client = AttachClient(lambda _projection: None, lambda _reason: None)
    client._connected = True
    writer = _Writer()
    client._writer = writer  # type: ignore[assignment]
    client._operator_cap = cap
    client._operator_nonce = operator_nonce()
    client._operator_salt = operator_nonce()
    client._authority_bearing = True
    expected = request_proof(
        cap, client_nonce=client._operator_nonce, server_salt=client._operator_salt
    )
    for call, op in ((client.prompt, "prompt"), (client.steer, "steer")):
        try:
            await asyncio.wait_for(call("hi", operator_message=True), timeout=0.2)
        except (TimeoutError, asyncio.TimeoutError):
            pass
        frame = writer.sent[-1]
        assert frame["op"] == op and frame["operator_cap"] == expected, frame
        # The private opt-in never reaches the wire.
        assert "_operator_message" not in frame
        # Without the opt-in (e.g. the phone daemon) nothing is presented.
        try:
            await asyncio.wait_for(call("hi"), timeout=0.2)
        except (TimeoutError, asyncio.TimeoutError):
            pass
        assert "operator_cap" not in writer.sent[-1]
    # A runtime this process did not start: nothing to present, even opted in.
    client._authority_bearing = False
    try:
        await asyncio.wait_for(client.prompt("hi", operator_message=True), timeout=0.2)
    except (TimeoutError, asyncio.TimeoutError):
        pass
    assert "operator_cap" not in writer.sent[-1]


# -- zero latency, both arrival orders (attestation bound to command_id) ------


def _chat_server(table: AttestationTable, notes: list[tuple[str, str, str]]) -> Any:
    """A bare RuntimeServer namespace carrying the real dispatch hooks' state."""

    class _Handle:
        def note_operator_chat(
            self, text: str, surface: str, proof: str = "", at_ms: int | None = None
        ) -> None:
            notes.append((text, surface, proof))

        async def prompt(self, text: str, **fields: Any) -> str:
            return "admitted"

    server = RuntimeServer.__new__(RuntimeServer)
    server._handle = _Handle()
    server._attest = types.SimpleNamespace(session_id="s1", table=table)
    server._record = types.SimpleNamespace(session_id="s1")
    server._operator_chat_prompt = None
    server._operator_chat_seq = 0
    return server


def _message_service(server: Any, table: AttestationTable) -> AttestService:
    return AttestService(
        "s1",
        verifier=_OkVerifier(),
        token_of=lambda _sock: b"tok",
        table=table,
        on_message_attested=server._on_operator_message_attested,
    )


def _message_frame(request_id: str, digest: str) -> dict[str, Any]:
    return {
        "op": "operator_message_attest",
        "session_id": "s1",
        "request_id": request_id,
        "text_sha256": digest,
    }


@pytest.mark.asyncio
async def test_prompt_before_attestation_upgrades_through_the_attest_listener() -> None:
    """The desktop forwards the message first and attests asynchronously: the
    late attestation for THAT request upgrades the already-noted chat message."""
    table = AttestationTable()
    notes: list[tuple[str, str, str]] = []
    server = _chat_server(table, notes)
    text = "I approve C"
    await RuntimeServer._dispatch(
        server,
        "prompt",
        {"op": "prompt", "text": text, "command_id": "11111111-1111-4111-8111-111111111111"},
        _authority(operator_proved=False),
    )
    assert notes[-1] == (text, "", "")  # no attestation yet
    assert server._operator_chat_prompt[:2] == (
        "11111111-1111-4111-8111-111111111111",
        message_digest(text),
    )
    service = _message_service(server, table)
    reply = await service._frame_inner(
        b"tok",
        json.dumps(
            _message_frame("11111111-1111-4111-8111-111111111111", message_digest(text))
        ).encode(),
    )
    assert reply == {"ok": True}
    assert notes[-1] == (text, "desktop", "app-signature")
    # The row was spent single-use by the upgrade: a second prompt cannot reuse it.
    await RuntimeServer._dispatch(
        server,
        "prompt",
        {"op": "prompt", "text": text, "command_id": "11111111-1111-4111-8111-111111111111"},
        _authority(operator_proved=False),
    )
    assert notes[-1] == (text, "", "")
    assert (
        table.consume_message("s1", "11111111-1111-4111-8111-111111111111", message_digest(text))
        is False
    )


@pytest.mark.asyncio
async def test_a_late_attestation_for_an_older_request_does_not_upgrade_newer_prompt() -> None:
    table = AttestationTable()
    notes: list[tuple[str, str, str]] = []
    server = _chat_server(table, notes)
    await RuntimeServer._dispatch(
        server,
        "prompt",
        {
            "op": "prompt",
            "text": "old answer",
            "command_id": "33333333-3333-4333-8333-333333333333",
        },
        _authority(operator_proved=False),
    )
    await RuntimeServer._dispatch(
        server,
        "prompt",
        {
            "op": "prompt",
            "text": "new answer",
            "command_id": "44444444-4444-4444-8444-444444444444",
        },
        _authority(operator_proved=False),
    )
    assert notes[-1] == ("new answer", "", "")
    digest = message_digest("old answer")
    service = _message_service(server, table)
    assert await service._frame_inner(
        b"tok", json.dumps(_message_frame("33333333-3333-4333-8333-333333333333", digest)).encode()
    ) == {"ok": True}
    # No upgrade for the newer prompt, and the old row is left alone (unconsumed).
    assert notes[-1] == ("new answer", "", "")
    assert table.consume_message("s1", "33333333-3333-4333-8333-333333333333", digest) is True


@pytest.mark.asyncio
async def test_identical_text_with_two_request_ids_does_not_cross_consume() -> None:
    table = AttestationTable()
    notes: list[tuple[str, str, str]] = []
    server = _chat_server(table, notes)
    text = "yes"
    digest = message_digest(text)
    # Attestation-before-prompt order: the row names req-1, the prompt req-2.
    table.record(
        "s1",
        "11111111-1111-4111-8111-111111111111",
        app_attest.MESSAGE_ACT,
        {app_attest.MESSAGE_DIGEST_KEY: [digest]},
        [],
    )
    await RuntimeServer._dispatch(
        server,
        "prompt",
        {"op": "prompt", "text": text, "command_id": "22222222-2222-4222-8222-222222222222"},
        _authority(operator_proved=False),
    )
    assert notes[-1] == (text, "", "")
    # The row for req-1 is NOT burned by the same-words prompt of req-2.
    assert table.consume_message("s1", "11111111-1111-4111-8111-111111111111", digest) is True

    # Prompt-before-attestation order: req-2 is now the latest prompt; an
    # attestation for req-1 (same words) must not upgrade it and stays live
    # (the attest frame records its own row for req-1).
    await RuntimeServer._dispatch(
        server,
        "prompt",
        {"op": "prompt", "text": text, "command_id": "22222222-2222-4222-8222-222222222222"},
        _authority(operator_proved=False),
    )
    service = _message_service(server, table)
    assert await service._frame_inner(
        b"tok", json.dumps(_message_frame("11111111-1111-4111-8111-111111111111", digest)).encode()
    ) == {"ok": True}
    assert notes[-1] == (text, "", "")
    # The row is still there for the prompt that DOES carry req-1.
    await RuntimeServer._dispatch(
        server,
        "prompt",
        {"op": "prompt", "text": text, "command_id": "11111111-1111-4111-8111-111111111111"},
        _authority(operator_proved=False),
    )
    assert notes[-1] == (text, "desktop", "app-signature")
    assert table.consume_message("s1", "11111111-1111-4111-8111-111111111111", digest) is False


@pytest.mark.asyncio
async def test_wrong_digest_stays_chat_attestation_before_prompt() -> None:
    table = AttestationTable()
    notes: list[tuple[str, str, str]] = []
    server = _chat_server(table, notes)
    table.record(
        "s1",
        "11111111-1111-4111-8111-111111111111",
        app_attest.MESSAGE_ACT,
        {app_attest.MESSAGE_DIGEST_KEY: [message_digest("the attested words")]},
        [],
    )
    await RuntimeServer._dispatch(
        server,
        "prompt",
        {
            "op": "prompt",
            "text": "other words",
            "command_id": "11111111-1111-4111-8111-111111111111",
        },
        _authority(operator_proved=False),
    )
    assert notes[-1] == ("other words", "", "")
    # Same for the late-attestation callback: the attested digest is not this text.
    server._operator_chat_prompt = (
        "11111111-1111-4111-8111-111111111111",
        message_digest("other words"),
        "other words",
        time.monotonic(),
        int(time.time() * 1000),
        server._operator_chat_seq,
    )
    server._on_operator_message_attested(
        "s1", "11111111-1111-4111-8111-111111111111", message_digest("the attested words")
    )
    assert notes[-1] == ("other words", "", "")


def test_the_upgrade_callback_ignores_another_session_and_an_expired_prompt() -> None:
    table = AttestationTable()
    notes: list[tuple[str, str, str]] = []
    server = _chat_server(table, notes)
    digest = message_digest("yes")
    table.record(
        "s1",
        "11111111-1111-4111-8111-111111111111",
        app_attest.MESSAGE_ACT,
        {app_attest.MESSAGE_DIGEST_KEY: [digest]},
        [],
    )
    server._operator_chat_prompt = (
        "11111111-1111-4111-8111-111111111111",
        digest,
        "yes",
        time.monotonic(),
        int(time.time() * 1000),
        server._operator_chat_seq,
    )
    server._on_operator_message_attested(
        "other", "11111111-1111-4111-8111-111111111111", digest
    )  # another session
    assert notes == []
    server._operator_chat_prompt = (
        "11111111-1111-4111-8111-111111111111",
        digest,
        "yes",
        time.monotonic() - app_attest.ATTESTATION_TTL_S - 1.0,
        int(time.time() * 1000),
        server._operator_chat_seq,
    )
    server._on_operator_message_attested(
        "s1", "11111111-1111-4111-8111-111111111111", digest
    )  # too old
    assert notes == []
    assert table.consume_message("s1", "11111111-1111-4111-8111-111111111111", digest) is True


# -- agent review round 1: equality quoting, original wall-clock, sequence ----


def test_a_fragment_of_the_operators_message_is_not_their_answer() -> None:
    """R1-1: a substring ("C", "prov", "I approve") or a superstring is the
    model's invention, not the operator's answer; only the whole message counts."""
    queue = _RecordingQueue()
    session = _session(queue)
    session.note_verified_operator_chat("I approve C", "desktop")
    for fragment in (
        "C",
        "c",
        "I approve",
        "I approv",
        "prov",
        "I approve C now",
        "C please",
        "yes",
    ):
        assert _withdraw(session, queue, {"q0": [fragment]}) == "chat", fragment
    # The whole message (whitespace collapsed, casefolded) is the operator's answer.
    assert _withdraw(session, queue, {"q0": ["  i   approve c "]}) == "desktop"


def test_multi_question_cells_that_differ_from_the_whole_message_stay_chat() -> None:
    """R1-1: a multi-cell answer whose cells are fragments of the message fails
    closed to chat; every cell must BE the whole operator message."""
    queue = _RecordingQueue()
    session = _session(queue)
    message = "B for lookup, C for screening"
    session.note_verified_operator_chat(message, "desktop")
    assert _withdraw(session, queue, {"q0": ["B for lookup"], "q1": ["C for screening"]}) == "chat"
    same = {"q0": [message], "q1": [message]}
    assert _withdraw(session, queue, same) == "desktop"


class _SessionHandle:
    """A serving-handle double that drives the REAL Session record."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def note_operator_chat(
        self, text: str, surface: str, proof: str = "", at_ms: int | None = None
    ) -> None:
        self.session.note_verified_operator_chat(text, surface, proof, at_ms=at_ms)

    async def prompt(self, text: str, **fields: Any) -> str:
        return "admitted"


@pytest.mark.asyncio
async def test_a_late_attestation_carries_the_prompts_own_wall_time_not_now(
    tmp_path: Path,
) -> None:
    """R1-2a: the upgrade notes the ORIGINAL prompt's wall-clock arrival time.

    An ask created AFTER the operator's message (but before the late
    attestation arrived) stays chat: the attestation's own arrival must not
    satisfy ``created_at <= at_ms``."""
    queue: AskQueue = _queue(tmp_path, FakeSession())
    ask_id = str(
        queue.enqueue([{"id": "q0", "question": "Which? (0)", "options": []}], None)["details"][
            "ask_id"
        ]
    )
    created_at = int(queue.find(ask_id)["created_at"])
    text = "I approve C"
    digest = message_digest(text)
    command = "11111111-1111-4111-8111-111111111111"
    session = _session(queue)

    table = AttestationTable()
    table.record(
        "s1", command, app_attest.MESSAGE_ACT, {app_attest.MESSAGE_DIGEST_KEY: [digest]}, []
    )
    server = RuntimeServer.__new__(RuntimeServer)
    server._handle = _SessionHandle(session)
    server._attest = types.SimpleNamespace(session_id="s1", table=table)
    server._record = types.SimpleNamespace(session_id="s1")
    server._operator_chat_prompt = (command, digest, text, time.monotonic(), created_at - 5000, 7)
    server._operator_chat_seq = 7

    server._on_operator_message_attested("s1", command, digest)

    assert session._verified_operator_chat is not None
    assert session._verified_operator_chat[:3] == ("desktop", "app-signature", text)
    assert session._verified_operator_chat[3] == created_at - 5000  # the prompt's time, not now
    outcome = session.withdraw_ask(ask_id, reason="answered_in_chat", answers={"q0": [text]})
    assert outcome["ok"] is True, outcome
    record = queue.find(ask_id)
    assert record is not None and record["answered_by"] == {"surface": "chat"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"locality": "remote"},  # relayed / mesh
        {"kind": "daemon", "input_surface": "mobile"},  # the phone daemon
    ],
)
async def test_a_newer_remote_or_daemon_prompt_invalidates_a_pending_upgrade(
    overrides: dict[str, Any],
) -> None:
    """R1-2b: ANY newer prompt/steer — even a remote or phone-daemon one —
    makes the older operator message no longer the newest: its pending late
    attestation must NOT upgrade the session record and must NOT be consumed."""
    table = AttestationTable()
    command = "11111111-1111-4111-8111-111111111111"
    text = "I approve C"
    digest = message_digest(text)
    session = _session(_RecordingQueue())
    server = RuntimeServer.__new__(RuntimeServer)
    server._handle = _SessionHandle(session)
    server._attest = types.SimpleNamespace(session_id="s1", table=table)
    server._record = types.SimpleNamespace(session_id="s1")
    server._operator_chat_prompt = None
    server._operator_chat_seq = 0

    # The operator's own (capability-proved) local prompt arrives first.
    await RuntimeServer._dispatch(
        server,
        "prompt",
        {"op": "prompt", "text": text, "command_id": command},
        _authority(operator_proved=True),
    )
    assert session._verified_operator_chat is not None
    assert server._operator_chat_prompt is not None

    # A NEWER prompt from another origin arrives before the attestation does.
    await RuntimeServer._dispatch(
        server,
        "prompt",
        {
            "op": "prompt",
            "text": "hey from elsewhere",
            "command_id": "22222222-2222-4222-8222-222222222222",
        },
        _authority(operator_proved=True, **overrides),
    )
    assert session._verified_operator_chat is None  # the newer message cleared it
    assert server._operator_chat_prompt is None

    # The late attestation for the OLDER request names nothing latest: no
    # upgrade, and the row is left unconsumed to expire.
    service = _message_service(server, table)
    reply = await service._frame_inner(b"tok", json.dumps(_message_frame(command, digest)).encode())
    assert reply == {"ok": True}
    assert session._verified_operator_chat is None
    assert table.consume_message("s1", command, digest) is True
