"""Typed local signing refusals on AttachClient / AttachedSession / desktop route.

A non-spawning client on a runtime advertising ``operator-signature-v1`` that
cannot sign locally must NEVER send a known-doomed unsigned approval or slash:
it raises a typed ``OperatorAuthorityRequired`` subclass with a specific code and
keyed sentence, the card stays pending, and Deny keeps working.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator.harness.approval import (
    CARD_APPROVAL_REFUSED_NOTICE,
    mint_operator_cap,
    reset_operator_caps_for_tests,
)
from local_operator.mobile.attach_client import AttachClient
from local_operator.operator import trust
from local_operator.operator.keychain import KeyBackendError
from local_operator.operator.macos.keyagent import USAGE_REFUSED, KeyagentError
from local_operator.session.errors import (
    DECISION_SIGNER_UNAVAILABLE_NOTICE,
    OperatorAuthorityRequired,
    OperatorAuthorityUnconfigured,
    OperatorChallengeUnavailable,
    OperatorGestureNotCompleted,
    OperatorSignerUnavailable,
    admission_error,
)
from tests.unit.server.answer_outcomes import settled_answer
from tests.unit.session.runtime.test_approval_authority_seam import (
    _install_operator_key,
    _never_take_over,
    _park_a_card,
    _serve,
)


@pytest.fixture
def config_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    reset_operator_caps_for_tests()
    # Never touch the host's real /Library anchor in unit/loopback tests.
    monkeypatch.setattr(
        trust,
        "load_anchor",
        lambda uid=None: trust.AnchorLoad(
            anchor=None,
            path=trust.anchor_path(uid),
            root_owned=False,
            reason="test fixture: no installed anchor",
            exists=False,
        ),
    )
    yield tmp_path
    reset_operator_caps_for_tests()


def _bare_client(frame_reply: Any = None) -> tuple[Any, list[str]]:
    calls: list[str] = []

    async def fake_request_frame(op: str, **fields: Any) -> dict[str, Any]:
        calls.append(op)
        if frame_reply is not None:
            result = frame_reply(op, fields)
            if isinstance(result, Exception):
                raise result
            return result
        return {"op": "ack", "req": fields.get("req"), "challenge": "ab" * 32, "expires_s": 30}

    client = object.__new__(AttachClient)
    client._authority_bearing = False
    client._operator_cap = None
    client._operator_nonce = ""
    client._operator_salt = ""
    client._operator_signature_supported = True
    client._operator_signatures = {}
    client._session_id = "sess-1"
    client._on_operator_prompt = None
    client._requesting_challenge = False
    client._request_frame = fake_request_frame
    return client, calls


def _key_err_from_keyagent(kerr: KeyagentError) -> KeyBackendError:
    err = KeyBackendError(str(kerr), status=kerr.status)
    err.__cause__ = kerr
    return err


def _feed_approval_gate(remote: Any, rid: str) -> None:
    """Give the facade's frontend-store gate view the pending approval row.

    ``_serve``'s ``_AttachableSession`` holds a separate ``FrontendStateStore``
    from ``handle._fold.projection``, so parking on the handle alone does not
    populate ``remote.pending_gates``. ``answer_gate`` only reads gate identity
    (request_id, kind, question_index) from here and does the real work over
    ``remote._client`` on the live socket.
    """
    row = SimpleNamespace(request_id=rid, kind="approval", question_index=0)
    remote._frontend_store = SimpleNamespace(pending_gates=(row,), pending_gate=row)


def _inert_remote(**overrides: Any) -> Any:
    """A bridge remote double with inert pool lifecycle calls and real overrides."""

    class _Remote(SimpleNamespace):
        def __getattr__(self, name: str) -> Any:
            if name.startswith("_"):
                raise AttributeError(name)

            async def inert(*_a: Any, **_k: Any) -> Any:
                return None

            return inert

    base = {
        "is_cold": False,
        "frontend_state": SimpleNamespace(epoch="epoch-1"),
        **overrides,
    }
    return _Remote(**base)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["absent", "unverified", "killed", "protocol"])
async def test_broken_keyagent_kinds_raise_signer_unavailable_and_send_nothing(kind: str) -> None:
    sign_calls: list[str] = []

    def fail_sign(**_kw: Any) -> Any:
        sign_calls.append("sign")
        raise _key_err_from_keyagent(KeyagentError(kind, f"helper {kind}"))

    import local_operator.mobile.attach_client as ac

    orig = ac.sign_challenge
    ac.sign_challenge = fail_sign
    try:
        client, wire_calls = _bare_client()
        frame = {"op": "approval_answer", "request_id": "card-1", "approved": True, "req": 1}
        with pytest.raises(OperatorSignerUnavailable) as caught:
            await client._present_operator_signature(dict(frame))
    finally:
        ac.sign_challenge = orig

    exc = caught.value
    assert exc.code == "operator_signer_unavailable"
    assert exc.trigger == "approval_answer"
    assert isinstance(exc, OperatorAuthorityRequired)
    text = str(exc)
    assert "local operator-key signing" in text and "this computer" in text
    assert "authorise it from the machine running the session" not in text
    assert "file-only" not in text
    assert sign_calls == ["sign"]
    assert wire_calls == ["operator_challenge"], f"only a challenge may cross: {wire_calls}"


@pytest.mark.asyncio
async def test_usage_refusal_is_broken_signer_not_user_cancel() -> None:
    def fail_sign(**_kw: Any) -> Any:
        raise _key_err_from_keyagent(
            KeyagentError("refused", "bad flag", site=USAGE_REFUSED, status=None)
        )

    import local_operator.mobile.attach_client as ac

    monkey = ac.sign_challenge
    ac.sign_challenge = fail_sign
    try:
        client, _ = _bare_client()
        with pytest.raises(OperatorSignerUnavailable):
            await client._present_operator_signature(
                {"op": "approval_answer", "request_id": "c", "approved": True}
            )
    finally:
        ac.sign_challenge = monkey


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "factory",
    [
        lambda: _key_err_from_keyagent(KeyagentError("cancelled", "user cancelled")),
        lambda: _key_err_from_keyagent(KeyagentError("timeout", "timed out")),
        lambda: _key_err_from_keyagent(
            KeyagentError("refused", "cancelled", status=-128, site="signature")
        ),
        lambda: _key_err_from_keyagent(
            KeyagentError("refused", "touch id failed", status=-25293, site="signature")
        ),
        lambda: KeyBackendError("auth failed", status=-25293),
    ],
)
async def test_cancel_timeout_and_auth_failed_raise_gesture_not_completed(factory: Any) -> None:
    import local_operator.mobile.attach_client as ac

    orig = ac.sign_challenge
    ac.sign_challenge = lambda **_kw: (_ for _ in ()).throw(factory())
    try:
        client, wire_calls = _bare_client()
        with pytest.raises(OperatorGestureNotCompleted) as caught:
            await client._present_operator_signature(
                {"op": "approval_answer", "request_id": "c", "approved": True}
            )
    finally:
        ac.sign_challenge = orig
    assert caught.value.code == "operator_gesture_not_completed"
    assert str(caught.value) == (
        "Authorisation wasn't completed (cancelled or timed out) — nothing was approved. "
        "Approve again to retry, or deny."
    )
    assert wire_calls == ["operator_challenge"]


@pytest.mark.asyncio
async def test_no_operator_key_on_this_machine_maps_to_unconfigured() -> None:
    def fail_sign(**_kw: Any) -> Any:
        raise KeyBackendError(
            "no operator key on this machine — ask Local Operator to set up operator authority"
        )

    import local_operator.mobile.attach_client as ac

    orig = ac.sign_challenge
    ac.sign_challenge = fail_sign
    try:
        client, _ = _bare_client()
        with pytest.raises(OperatorAuthorityUnconfigured) as caught:
            await client._present_operator_signature(
                {"op": "approval_answer", "request_id": "c", "approved": True}
            )
    finally:
        ac.sign_challenge = orig
    assert caught.value.code == "operator_authority_unconfigured"
    assert "still waiting" in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["exception", "error_op", "bad_hex", "missing"])
async def test_challenge_minting_failures_raise_challenge_unavailable(mode: str) -> None:
    def reply(op: str, _fields: dict[str, Any]) -> Any:
        assert op == "operator_challenge"
        if mode == "exception":
            return TimeoutError("owner did not answer operator_challenge")
        if mode == "error_op":
            return {"op": "error", "message": "refused"}
        if mode == "bad_hex":
            return {"op": "ack", "challenge": "zz-not-hex"}
        return {"op": "ack"}

    import local_operator.mobile.attach_client as ac

    orig = ac.sign_challenge
    ac.sign_challenge = lambda **_kw: pytest.fail("sign_challenge must not run without a challenge")
    try:
        client, wire_calls = _bare_client(reply)
        with pytest.raises(OperatorChallengeUnavailable) as caught:
            await client._present_operator_signature(
                {"op": "approval_answer", "request_id": "c", "approved": True}
            )
    finally:
        ac.sign_challenge = orig
    assert caught.value.code == "operator_challenge_unavailable"
    assert caught.value.trigger == "approval_answer"
    assert "still waiting" in str(caught.value) and "challenge" in str(caught.value)
    assert wire_calls == ["operator_challenge"]


@pytest.mark.asyncio
async def test_new_codes_round_trip_through_admission_error_and_deny_is_ordinary() -> None:
    for cls in (
        OperatorSignerUnavailable,
        OperatorGestureNotCompleted,
        OperatorChallengeUnavailable,
    ):
        for trigger in ("approval_answer", "slash_result"):
            raised = cls(trigger=trigger)
            rebuilt = admission_error(cls.code, None, trigger)
            assert type(rebuilt) is cls
            assert str(rebuilt) == str(raised)
            assert rebuilt.code == cls.code
        # ``bridge_decide`` round-trips as its own closed token with decision copy
        # that never names ``/approvals`` gate loosening or a paired phone.
        decision = cls(trigger="bridge_decide")
        rebuilt_decision = admission_error(cls.code, None, "bridge_decide")
        assert type(rebuilt_decision) is cls
        assert rebuilt_decision is not None and rebuilt_decision.trigger == "bridge_decide"
        assert str(rebuilt_decision) == str(decision)
        assert "/approvals" not in str(decision)
        assert "phone" not in str(decision).lower()

        # Unknown trigger is dropped to "" and yields the command sentence.
        fallback = admission_error(cls.code, None, "evil prose; rm -rf /")
        assert isinstance(fallback, OperatorAuthorityRequired)
        assert fallback.trigger == ""

    # Deny (approved=False) and non-loosening frames never reach signing on a non-capable client.
    client, wire_calls = _bare_client()
    deny = {"op": "approval_answer", "request_id": "c", "approved": False}
    assert await client._present_operator_signature(dict(deny)) == deny
    assert wire_calls == []


@pytest.mark.asyncio
async def test_old_runtime_without_signature_capability_still_returns_frame_unchanged() -> None:
    import local_operator.mobile.attach_client as ac

    orig = ac.sign_challenge
    ac.sign_challenge = lambda **_kw: pytest.fail("must not sign for an old runtime")
    try:
        client, wire_calls = _bare_client()
        client._operator_signature_supported = False
        frame = {"op": "approval_answer", "request_id": "c", "approved": True, "req": 3}
        assert await client._present_operator_signature(dict(frame)) == frame
        assert wire_calls == []
    finally:
        ac.sign_challenge = orig


def _file_only_installed_anchor(monkeypatch: pytest.MonkeyPatch, config_root: Path) -> Any:
    anchor = _install_operator_key(config_root)
    monkeypatch.setattr(
        trust,
        "load_anchor",
        lambda uid=None: trust.AnchorLoad(
            anchor=anchor, path=trust.anchor_path(uid), root_owned=True, reason="ok", exists=True
        ),
    )
    return anchor


async def _connected_follower(config_root: Path, record: Any) -> Any:
    from local_operator.session.attached import AttachedSession

    remote = await AttachedSession.connect(
        record, "sess-1", config_dir=config_root, takeover_factory=_never_take_over
    )
    remote.subscribe(lambda _e: None)
    assert remote._client is not None
    assert remote._client._authority_bearing is False, "follower must NOT hold spawn capability"
    assert remote._client._operator_signature_supported is True
    return remote


async def _wait_pending_gate(remote: Any, request_id: str) -> None:
    deadline = asyncio.get_running_loop().time() + 5.0
    while remote._gate_for_request(request_id) is None:
        assert asyncio.get_running_loop().time() < deadline, "gate never reached follower"
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure_mode", "expected_cls", "expected_code"),
    [
        ("absent", OperatorSignerUnavailable, "operator_signer_unavailable"),
        ("cancelled", OperatorGestureNotCompleted, "operator_gesture_not_completed"),
        ("timeout", OperatorGestureNotCompleted, "operator_gesture_not_completed"),
        ("no-key", OperatorAuthorityUnconfigured, "operator_authority_unconfigured"),
        ("challenge-error", OperatorChallengeUnavailable, "operator_challenge_unavailable"),
        ("challenge-exc", OperatorChallengeUnavailable, "operator_challenge_unavailable"),
    ],
)
async def test_loopback_attach_client_failure_keeps_card_pending_and_deny_settles(
    config_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
    expected_cls: type,
    expected_code: str,
) -> None:
    import local_operator.mobile.attach_client as ac

    anchor = _file_only_installed_anchor(monkeypatch, config_root)
    live = await _serve(config_root, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    remote = None
    try:
        remote = await _connected_follower(config_root, live.record)
        client: AttachClient = remote._client
        card = await _park_a_card(live.handle)
        pending = live.handle._fold.projection.pending
        assert pending is not None
        rid = pending.request_id

        def broken_sign(**_kw: Any) -> Any:
            if failure_mode == "absent":
                raise _key_err_from_keyagent(KeyagentError("absent", "bundle missing"))
            if failure_mode == "cancelled":
                raise _key_err_from_keyagent(KeyagentError("cancelled", "cancelled"))
            if failure_mode == "timeout":
                raise _key_err_from_keyagent(KeyagentError("timeout", "timed out"))
            raise KeyBackendError("no operator key on this machine — set up operator authority")

        monkeypatch.setattr(ac, "sign_challenge", broken_sign)

        orig_rf = client._request_frame

        async def maybe_break_challenge(op: str, **fields: Any) -> Any:
            if op == "operator_challenge" and failure_mode == "challenge-error":
                return {"op": "error", "req": fields.get("req"), "message": "mint failed"}
            if op == "operator_challenge" and failure_mode == "challenge-exc":
                raise ConnectionError("challenge transport failed")
            return await orig_rf(op, **fields)

        monkeypatch.setattr(client, "_request_frame", maybe_break_challenge)

        with pytest.raises(expected_cls) as caught:
            await client.approval_answer(rid, True)
        assert caught.value.code == expected_code
        assert isinstance(caught.value, OperatorAuthorityRequired)
        if expected_code == "operator_signer_unavailable":
            assert "authorise it from the machine running the session" not in str(caught.value)
        # Card never settled, no orphaned pending ack future on the client.
        assert not card.done()
        assert live.handle._fold.projection.pending is not None
        assert client._pending == {}

        # Deny is ordinary and settles the real gate even while Allow is broken.
        await client.approval_answer(rid, False)
        assert await asyncio.wait_for(card, timeout=5) is False
        assert live.handle._fold.projection.pending is None
    finally:
        if remote is not None:
            await remote.dispose()
        await live.close(config_root)


@pytest.mark.asyncio
async def test_loopback_answer_gate_and_slash_result_propagate_typed_refusals(
    config_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import local_operator.mobile.attach_client as ac

    anchor = _file_only_installed_anchor(monkeypatch, config_root)
    live = await _serve(config_root, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    remote = None
    try:
        remote = await _connected_follower(config_root, live.record)

        def broken_sign(**_kw: Any) -> Any:
            raise _key_err_from_keyagent(KeyagentError("unverified", "signature mismatch"))

        monkeypatch.setattr(ac, "sign_challenge", broken_sign)

        # 1. slash_result loosening failure raises typed refusal, does not loosen.
        with pytest.raises(OperatorSignerUnavailable) as slash_err:
            await remote.route_shared_slash("approvals", "auto")
        assert slash_err.value.code == "operator_signer_unavailable"
        assert slash_err.value.trigger == "slash_result"
        assert "/approvals ask" in str(slash_err.value)
        assert live.handle._auto_approve is False

        # 2. answer_gate propagates typed refusal (never "no longer pending" or receipt).
        card = await _park_a_card(live.handle)
        pending = live.handle._fold.projection.pending
        assert pending is not None
        rid = pending.request_id
        _feed_approval_gate(remote, rid)

        with pytest.raises(OperatorSignerUnavailable) as gate_err:
            await remote.answer_gate(rid, approved=True, deadline=time.monotonic() + 10)
        assert gate_err.value.code == "operator_signer_unavailable"
        assert "no longer pending" not in str(gate_err.value)
        assert not card.done() and live.handle._fold.projection.pending is not None

        receipt = await remote.answer_gate(rid, approved=False, deadline=time.monotonic() + 10)
        assert receipt
        assert await asyncio.wait_for(card, timeout=5) is False
    finally:
        if remote is not None:
            await remote.dispose()
        await live.close(config_root)


@pytest.mark.asyncio
async def test_loopback_real_file_only_signature_admits_approval_and_loosening(
    config_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Positive control: real ES256 file-only key signs real runtime challenge."""
    anchor = _file_only_installed_anchor(monkeypatch, config_root)
    live = await _serve(config_root, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    remote = None
    try:
        remote = await _connected_follower(config_root, live.record)
        client: AttachClient = remote._client

        # Card approval by real signature.
        card = await _park_a_card(live.handle)
        pending = live.handle._fold.projection.pending
        assert pending is not None
        rid = pending.request_id
        detail = await client.approval_answer(rid, True)
        assert detail
        assert await asyncio.wait_for(card, timeout=5) is True
        assert live.handle._fold.projection.pending is None

        # Loosening slash_result by real signature.
        result = await client.slash_result("approvals", "auto")
        assert result is not None
        assert live.handle._auto_approve is True
    finally:
        if remote is not None:
            await remote.dispose()
        await live.close(config_root)


@pytest.mark.asyncio
async def test_spawn_capability_path_is_prompt_free_and_old_runtime_still_sends_unsigned(
    config_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import local_operator.mobile.attach_client as ac
    from local_operator.harness.approval import remember_operator_cap
    from local_operator.session.attached import AttachedSession

    anchor = _file_only_installed_anchor(monkeypatch, config_root)
    live = await _serve(config_root, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    remote = None
    try:
        # 1. Old runtime path (no operator-signature-v1): client sends unsigned as
        # before and receives the runtime's own generic typed refusal unchanged.
        remote = await _connected_follower(config_root, live.record)
        client: AttachClient = remote._client
        card = await _park_a_card(live.handle)
        pending = live.handle._fold.projection.pending
        assert pending is not None
        rid = pending.request_id
        monkeypatch.setattr(client, "_operator_signature_supported", False)
        with pytest.raises(OperatorAuthorityRequired) as legacy_refusal:
            await client.approval_answer(rid, True)
        assert str(legacy_refusal.value) == CARD_APPROVAL_REFUSED_NOTICE
        assert legacy_refusal.value.code == "operator_authority_required"
        assert not card.done()
        # Ordinary unsigned Deny still settles the old-path card.
        await client.approval_answer(rid, False)
        assert await asyncio.wait_for(card, timeout=5) is False
        await remote.dispose()
        remote = None

        # 2. Prompt-free spawn-capability path: this process holds and proved the
        # capability, never challenges/signs, and approves directly.
        cap = live.runtime._operator_cap
        assert cap is not None
        remember_operator_cap(live.record.pid, cap)
        remote = await AttachedSession.connect(
            live.record, "sess-1", config_dir=config_root, takeover_factory=_never_take_over
        )
        remote.subscribe(lambda _e: None)
        client2 = remote._client
        assert client2 is not None
        assert client2._authority_bearing is True
        monkeypatch.setattr(
            ac, "sign_challenge", lambda **_kw: pytest.fail("capable path must never sign")
        )
        card2 = await _park_a_card(live.handle)
        pending2 = live.handle._fold.projection.pending
        assert pending2 is not None and pending2.request_id != rid
        await asyncio.wait_for(client2.approval_answer(pending2.request_id, True), 10)
        assert await asyncio.wait_for(card2, timeout=5) is True
        assert live.handle._fold.projection.pending is None
    finally:
        if remote is not None:
            await remote.dispose()
        await live.close(config_root)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sign_failure", "expected_code", "expected_cls"),
    [
        (
            "absent_keyagent",
            "operator_signer_unavailable",
            OperatorSignerUnavailable,
        ),
        ("cancelled", "operator_gesture_not_completed", OperatorGestureNotCompleted),
        ("no_key", "operator_authority_unconfigured", OperatorAuthorityUnconfigured),
        ("challenge", "operator_challenge_unavailable", OperatorChallengeUnavailable),
    ],
)
async def test_desktop_http_route_loopback_422_still_pending_and_deny_200(
    config_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    sign_failure: str,
    expected_code: str,
    expected_cls: type,
) -> None:
    """Full real path: FastAPI route -> AttachedSession.answer_gate -> client -> RuntimeServer."""
    import os

    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.config import ConfigManager
    from local_operator.server.routes import capabilities, desktop_sessions
    from local_operator.server.utils.desktop_sessions import DesktopSessions

    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "signing-refusal-token")

    anchor = _file_only_installed_anchor(monkeypatch, config_root)
    live = await _serve(config_root, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    remote = None
    pool = DesktopSessions(config_root)
    app = None
    try:
        remote = await _connected_follower(config_root, live.record)
        card = await _park_a_card(live.handle)
        pending = live.handle._fold.projection.pending
        assert pending is not None and pending.kind == "approval"
        rid = pending.request_id
        _feed_approval_gate(remote, rid)
        real_answer_gate = remote.answer_gate

        import local_operator.mobile.attach_client as ac

        real_sign = ac.sign_challenge

        if sign_failure == "absent_keyagent":

            def broken_sign(**_kw: Any) -> Any:
                raise _key_err_from_keyagent(KeyagentError("absent", "missing bundle"))

            monkeypatch.setattr(ac, "sign_challenge", broken_sign)
        elif sign_failure == "cancelled":

            def cancelled_sign(**_kw: Any) -> Any:
                raise _key_err_from_keyagent(KeyagentError("cancelled", "user cancelled"))

            monkeypatch.setattr(ac, "sign_challenge", cancelled_sign)
        elif sign_failure == "no_key":

            def no_key_sign(**_kw: Any) -> Any:
                raise KeyBackendError("no operator key on this machine — setup needed")

            monkeypatch.setattr(ac, "sign_challenge", no_key_sign)
        elif sign_failure == "challenge":
            real_frame = remote._client._request_frame

            async def flaky_challenge(op: str, **fields: Any) -> Any:
                if op == "operator_challenge":
                    return {"op": "error", "req": fields.get("req"), "message": "no challenge"}
                return await real_frame(op, **fields)

            monkeypatch.setattr(remote._client, "_request_frame", flaky_challenge)

        app = FastAPI()
        app.state.config_manager = ConfigManager(config_root)
        app.state.desktop_sessions = pool
        app.include_router(desktop_sessions.router)
        app.include_router(capabilities.router)
        sid = await pool.create(str(config_root))
        epoch = "epoch-1"

        async with pool.session(sid) as bridge:
            bridge.remote = cast(Any, _inert_remote(answer_gate=real_answer_gate))
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://localhost",
                headers={"Authorization": "Bearer signing-refusal-token"},
            ) as http:
                url = f"/v1/desktop/sessions/{sid}/answers"
                # #6089: settle a 202 past the 75 ms grace before asserting the
                # refusal/receipt; local card assertions run after settlement.
                refused = await settled_answer(
                    app,
                    sid,
                    await http.post(
                        url,
                        json={"request_id": rid, "approved": True, "epoch": epoch},
                    ),
                    timeout=15.0,
                )
                assert refused.status_code == 422, refused.text
                detail = refused.json()["detail"]
                assert detail["code"] == expected_code, detail
                assert detail["still_pending"] is True, detail
                expected_text = str(expected_cls(trigger="approval_answer"))
                assert detail["text"] == expected_text, detail
                assert "question_no_longer_pending" not in detail.get("code", "")
                if expected_code == "operator_signer_unavailable":
                    assert "operator-key signing" in detail["text"]
                    assert "Denying it works from here" in detail["text"]
                    assert "Touch ID" not in detail["text"]
                elif expected_code == "operator_gesture_not_completed":
                    assert detail["text"] == (
                        "Authorisation wasn't completed (cancelled or timed out) — "
                        "nothing was approved. Approve again to retry, or deny."
                    )
                elif expected_code == "operator_challenge_unavailable":
                    assert "authorisation challenge" in detail["text"]
                    assert "Denying it works from here" in detail["text"]
                else:
                    assert "Denying it works from here" in detail["text"]
                assert not card.done()
                assert live.handle._fold.projection.pending is not None

                # Deny is untouched and settles through the same HTTP route (200).
                monkeypatch.setattr(ac, "sign_challenge", real_sign)
                denied = await settled_answer(
                    app,
                    sid,
                    await http.post(
                        url,
                        json={"request_id": rid, "approved": False, "epoch": epoch},
                    ),
                    timeout=15.0,
                )
                assert denied.status_code == 200, denied.text
                assert await asyncio.wait_for(card, timeout=5) is False
                assert live.handle._fold.projection.pending is None
    finally:
        if app is not None and getattr(app.state, "answer_applier", None) is not None:
            await app.state.answer_applier.close()
        await pool.close()
        if remote is not None:
            await remote.dispose()
        await live.close(config_root)


@pytest.mark.asyncio
async def test_desktop_prv_branch_keeps_422_without_still_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.config import ConfigManager
    from local_operator.server.routes import capabilities, desktop_sessions
    from local_operator.server.utils.desktop_sessions import DesktopSessions

    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "prv-token")

    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(desktop_sessions.router)
    app.include_router(capabilities.router)
    sid = await pool.create(str(tmp_path))

    async def noop(*_a: Any, **_k: Any) -> None:
        return None

    async def refuse_prv(*_a: Any, **_k: Any) -> Any:
        raise OperatorSignerUnavailable(trigger="approval_answer")

    remote_stub = _inert_remote(answer_profile_action=refuse_prv)
    try:
        async with pool.session(sid) as bridge:
            bridge.remote = cast(Any, remote_stub)
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://localhost",
                headers={"Authorization": "Bearer prv-token"},
            ) as http:
                resp = await settled_answer(
                    app,
                    sid,
                    await http.post(
                        f"/v1/desktop/sessions/{sid}/answers",
                        json={
                            "request_id": "prv_" + "A" * 32,
                            "approved": True,
                            "epoch": "epoch-1",
                        },
                    ),
                    timeout=15.0,
                )
                assert resp.status_code == 422, resp.text
                detail = resp.json()["detail"]
                assert detail["code"] == "operator_signer_unavailable"
                assert "still_pending" not in detail
    finally:
        applier = getattr(app.state, "answer_applier", None)
        if applier is not None:
            await applier.close()
        await pool.close()


def test_keyagent_lookup_timeout_vs_sign_timeout_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MINOR-1: lookup timeout (before any sheet) is a signer failure; sign timeout is a gesture."""
    from local_operator.mobile.attach_client import _local_signing_refusal
    from local_operator.operator.keychain import SecureEnclaveBackend
    from local_operator.operator.macos import keyagent as keyagent_mod

    def timeout_public() -> bytes:
        raise KeyagentError("timeout", "the key agent did not answer within 10s")

    backend = SecureEnclaveBackend()
    monkeypatch.setattr(backend, "_client", lambda: SimpleNamespace(public=timeout_public))
    with pytest.raises(KeyBackendError) as lookup_caught:
        backend.load()
    assert lookup_caught.value.phase == "load"
    for trig in ("bridge_decide", "approval_answer", "slash_result"):
        refusal = _local_signing_refusal(lookup_caught.value, trigger=trig)
        assert isinstance(refusal, OperatorSignerUnavailable), trig
        assert refusal.code == "operator_signer_unavailable"
        assert refusal.trigger == trig

    # Sign site: a real load() returns a signer, then its sign() times out after the sheet.
    point = b"\x04" + b"\x01" * 64

    class _TimeoutSignClient:
        # Mirror KeyagentClient's keyword parameters so callers on branches adding
        # `bundle=` at construction or `reason=` on sign() don't TypeError on this stub,
        # while unexpected keyword typos still fail closed.
        def __init__(self, *, tag: str, bundle: Path | None = None) -> None:
            self.tag = tag
            self.bundle = bundle

        def public(self) -> bytes:
            return point

        def sign(
            self,
            _message: bytes,
            *,
            timeout: float | None = None,
            reason: str | None = None,
        ) -> bytes:
            raise KeyagentError("timeout", "the key agent did not answer within 60s")

    monkeypatch.setattr(keyagent_mod, "KeyagentClient", _TimeoutSignClient)
    signer = SecureEnclaveBackend().load()
    assert signer is not None
    with pytest.raises(KeyBackendError) as sign_caught:
        signer.sign(b"message")
    assert sign_caught.value.phase == "sign"
    sign_refusal = _local_signing_refusal(sign_caught.value, trigger="bridge_decide")
    assert isinstance(sign_refusal, OperatorGestureNotCompleted)
    assert sign_refusal.code == "operator_gesture_not_completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("site_target", [True, False])
async def test_bridge_decide_local_failures_are_decision_typed_not_gate_copy(
    site_target: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import local_operator.mobile.attach_client as ac
    from local_operator.browser_bridge.site_approval import site_ask_question

    ask_id = "a-site" if site_target else "a-bridge"
    if site_target:
        card = site_ask_question(
            origin="https://docs.example",
            node_name="node-a",
            node_device_id="d_node",
            entry_id="e-1",
        )
        qid = str(card["question_id"])
    else:
        qid = "bmsg_" + "cd" * 16

    def absent_sign(**_kw: Any) -> Any:
        raise _key_err_from_keyagent(KeyagentError("absent", "bundle missing"))

    monkeypatch.setattr(ac, "sign_challenge", absent_sign)
    client, wire_calls = _bare_client()
    frame = {"op": "bridge_decide", "ask_id": ask_id, "question_id": qid, "word": "approve"}
    with pytest.raises(OperatorSignerUnavailable) as caught:
        await client._present_operator_signature(dict(frame))
    assert caught.value.code == "operator_signer_unavailable"
    assert caught.value.trigger == "bridge_decide"
    assert str(caught.value) == DECISION_SIGNER_UNAVAILABLE_NOTICE
    assert "/approvals" not in str(caught.value)
    assert "phone" not in str(caught.value).lower()
    assert "gate" not in str(caught.value).lower()
    assert wire_calls == ["operator_challenge"], wire_calls

    # Gesture cancelled / timed out: reuses the phone-free, /approvals-free card copy.
    def cancel_sign(**_kw: Any) -> Any:
        raise _key_err_from_keyagent(KeyagentError("cancelled", "user cancelled"))

    monkeypatch.setattr(ac, "sign_challenge", cancel_sign)
    client, wire_calls = _bare_client()
    with pytest.raises(OperatorGestureNotCompleted) as gesture_caught:
        await client._present_operator_signature(dict(frame))
    assert gesture_caught.value.trigger == "bridge_decide"
    assert "/approvals" not in str(gesture_caught.value)
    assert "phone" not in str(gesture_caught.value).lower()
    assert wire_calls == ["operator_challenge"]

    # No operator key on this computer: unconfigured code with no gate or phone copy.
    def no_key_sign(**_kw: Any) -> Any:
        raise KeyBackendError("no operator key on this machine — set up operator authority")

    monkeypatch.setattr(ac, "sign_challenge", no_key_sign)
    client, _ = _bare_client()
    with pytest.raises(OperatorAuthorityUnconfigured) as unconf_caught:
        await client._present_operator_signature(dict(frame))
    assert unconf_caught.value.trigger == "bridge_decide"
    assert "/approvals" not in str(unconf_caught.value)
    assert "phone" not in str(unconf_caught.value).lower()

    # Capability holder (spawn capability) never challenges/signs: frame untouched.
    client_cap, cap_calls = _bare_client()
    client_cap._authority_bearing = True
    assert await client_cap._present_operator_signature(dict(frame)) == frame
    assert cap_calls == []


@pytest.mark.asyncio
async def test_ask_verdict_keeps_typed_authority_code_and_plain_refusal_shape() -> None:
    from local_operator.session.attached import AttachedSession

    facade = object.__new__(AttachedSession)

    async def raise_authority() -> str:
        raise OperatorSignerUnavailable(trigger="bridge_decide")

    verdict = await facade._ask_verdict(raise_authority)
    assert verdict == {
        "ok": False,
        "error": DECISION_SIGNER_UNAVAILABLE_NOTICE,
        "code": "operator_signer_unavailable",
    }

    async def raise_plain() -> str:
        raise RuntimeError("already answered by desktop.")

    assert await facade._ask_verdict(raise_plain) == {
        "ok": False,
        "error": "already answered by desktop.",
    }


@pytest.mark.asyncio
async def test_unnoted_site_bridge_decide_keeps_runtime_challenge_refusal_message(
    config_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real runtime refuses an unverified site decide challenge; its specific copy survives."""
    import local_operator.mobile.attach_client as ac
    from local_operator.browser_bridge.site_approval import site_ask_question

    anchor = _file_only_installed_anchor(monkeypatch, config_root)
    live = await _serve(config_root, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    remote = None
    try:
        remote = await _connected_follower(config_root, live.record)
        card = site_ask_question(
            origin="https://docs.example",
            node_name="node-a",
            node_device_id="d_node",
            entry_id="entry-unnoted",
        )
        qid = str(card["question_id"])
        wire_ops: list[str] = []
        orig_on_request = live.runtime._on_request

        async def spy_on_request(frame: dict[str, Any], conn: Any) -> None:
            if frame.get("op"):
                wire_ops.append(str(frame["op"]))
            await orig_on_request(frame, conn)

        monkeypatch.setattr(live.runtime, "_on_request", spy_on_request)
        monkeypatch.setattr(
            ac,
            "sign_challenge",
            lambda **_kw: pytest.fail("must never sign when challenge was refused"),
        )

        # Direct bridge_decide without bridge_decision_target's verification note:
        # operator_challenge refuses at server.py's site_card_verified gate.
        verdict = await remote.bridge_decide("a-site", qid, "approve")
        assert verdict["ok"] is False, verdict
        assert verdict.get("code") == "operator_challenge_unavailable", verdict
        assert "not from a phone or the node itself" in str(verdict["error"]), verdict
        assert "updated to the latest release" in str(verdict["error"]), verdict
        assert "/approvals" not in str(verdict["error"])
        assert "operator_challenge" in wire_ops and "bridge_decide" not in wire_ops
    finally:
        if remote is not None:
            await remote.dispose()
        await live.close(config_root)


@pytest.mark.asyncio
@pytest.mark.parametrize("word", ["Approve", "Deny"])
async def test_desktop_route_bridge_decide_signer_failure_422_not_409_and_card_open(
    config_root: Path, monkeypatch: pytest.MonkeyPatch, word: str
) -> None:
    """Site bridge_decide local signer failure: 422 typed code + still_pending, not 409."""
    import os

    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.browser_bridge.site_approval import site_ask_question
    from local_operator.config import ConfigManager
    from local_operator.server.routes import capabilities, desktop_sessions
    from local_operator.server.utils.desktop_sessions import DesktopSessions

    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "decide-token")

    anchor = _file_only_installed_anchor(monkeypatch, config_root)
    live = await _serve(config_root, operator_cap=mint_operator_cap(), operator_anchor=anchor)
    remote = None
    pool = DesktopSessions(config_root)
    try:
        remote = await _connected_follower(config_root, live.record)
        card_q = site_ask_question(
            origin="https://docs.example",
            node_name="node-a",
            node_device_id="d_node",
            entry_id="entry-route",
        )
        ask_row = SimpleNamespace(ask_id="a-site", questions=[card_q])
        remote._frontend_store = SimpleNamespace(
            state=SimpleNamespace(epoch="epoch-1", asks=[ask_row])
        )

        wire_ops: list[str] = []
        orig_on_request = live.runtime._on_request

        async def spy_on_request(frame: dict[str, Any], conn: Any) -> None:
            if frame.get("op"):
                wire_ops.append(str(frame["op"]))
            await orig_on_request(frame, conn)

        monkeypatch.setattr(live.runtime, "_on_request", spy_on_request)

        import local_operator.mobile.attach_client as ac

        def broken_sign(**_kw: Any) -> Any:
            raise _key_err_from_keyagent(KeyagentError("absent", "missing bundle"))

        monkeypatch.setattr(ac, "sign_challenge", broken_sign)

        app = FastAPI()
        app.state.config_manager = ConfigManager(config_root)
        app.state.desktop_sessions = pool
        app.include_router(desktop_sessions.router)
        app.include_router(capabilities.router)
        sid = await pool.create(str(config_root))

        async with pool.session(sid) as bridge:
            bridge.remote = remote
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://localhost",
                headers={"Authorization": "Bearer decide-token"},
            ) as http:
                from local_operator.server.routes.desktop_answer_intents import (
                    ensure_answer_applier,
                )

                applier = ensure_answer_applier(app)

                async def _refusal(response: Any) -> tuple[int, Any]:
                    """The refusal the POST answered: synchronously inside the
                    grace, or recorded on the durable intent (202 acceptance)."""
                    if response.status_code != 202:
                        return response.status_code, response.json()["detail"]
                    settled = await applier.wait_settled(
                        sid, response.json()["result"]["intent_id"], 5.0
                    )
                    assert settled is not None and settled["state"] == "failed", settled
                    return (
                        int(settled["detail"]["http_status"]),
                        settled["detail"]["detail"],
                    )

                url = f"/v1/desktop/sessions/{sid}/answers"
                refused = await http.post(
                    url,
                    json={"ask_id": "a-site", "answers": {"site-access": [word]}},
                )
                status, detail = await _refusal(refused)
                assert status == 422, (refused.text, detail)
                assert detail["code"] == "operator_signer_unavailable", detail
                assert detail["still_pending"] is True, detail
                assert detail["text"] == DECISION_SIGNER_UNAVAILABLE_NOTICE
                assert "/approvals" not in detail["text"]
                assert "phone" not in detail["text"].lower()
                assert "operator_challenge" in wire_ops
                assert "bridge_decide" not in wire_ops, wire_ops
                assert remote._frontend_store.state.asks == [ask_row]

                # Ordinary non-authority refusal verdicts on the same branch keep 409.
                async def plain_refuse(*_a: Any) -> dict[str, Any]:
                    return {"ok": False, "error": "already answered by desktop."}

                bridge.remote = _inert_remote(
                    frontend_state=SimpleNamespace(epoch="epoch-1", asks=[ask_row]),
                    bridge_decide=plain_refuse,
                )
                ordinary = await http.post(
                    url,
                    json={"ask_id": "a-site", "answers": {"site-access": [word]}},
                )
                status, detail = await _refusal(ordinary)
                assert status == 409, (ordinary.text, detail)
                assert detail == "already answered by desktop."
    finally:
        await pool.close()
        if remote is not None:
            await remote.dispose()
        await live.close(config_root)
