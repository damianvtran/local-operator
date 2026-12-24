"""A paired phone's signed ask answer, end to end over the real relay and runtime.

THE CLAIM. A signature by the key an operator-signed certificate names, over the exact
stored question, the exact answer and a single-use challenge, makes a phone answer the
operator's (``phone``), and the dangerous-delete guard accepts it. Nothing else does.

THE RULE EVERY NEGATIVE CELL ASSERTS TWICE. A proof decides the LABEL, never delivery:
so each cell checks that the record is untrusted AND that the answer was applied. A
cell that only checked the label would pass if the answer had been thrown away.

What is real: ``RuntimeServer`` on its own socket, ``MobileDaemon`` dialling it, the
relay's HTTP routes, ``ServingSessionHandle``, ``AskQueue``'s log on disk, the
certificate and every signature, and ``check_tool_call`` on ``rm -rf <victim>`` with a
judge that always blocks. What is synthetic: the operator key (a file key, in a temp
config root) and the anchor's ``presence`` flag, because a presence-backed key cannot
be made without a real prompt. Nothing is executed and no real key is read.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import time
import types
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
import pytest_asyncio

from local_operator.asks import answer_proof, store
from local_operator.asks.queue import _question_shape
from local_operator.asks.surfaces import GUARD_TRUSTED_SURFACES
from local_operator.harness.approval import (
    mint_operator_cap,
    reset_operator_caps_for_tests,
)
from local_operator.operator.verify import key_id_for
from local_operator.paths import config_dir
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.runtime.types import ASK_PROOF_CAPABILITY
from tests.unit.session.runtime import test_approval_authority_seam as seam
from tests.unit.session.runtime.test_ask_answer_surface_stamp import _Rig, _Session

#: One real pixel: the runtime decodes an answer's images, so filler bytes are refused.
_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJ"
    "RU5ErkJggg=="
)


class _PhoneSession(_Session, seam._AttachableSession):
    """The seam's attachable session double with the REAL ask queue behind it."""

    def __init__(self, rig: _Rig) -> None:
        seam._AttachableSession.__init__(self)
        self._queue = rig.queue
        self.session_id = rig.session_id
        self.attachments: Any = None

    def respond_ask(self, ask_id: str, answers: Any, by: Any = "unknown", **extra: Any) -> Any:
        self.attachments = extra.get("attachments")
        return self._queue.respond(ask_id, answers, by=by)


class _Phone:
    """One paired phone, one relay, one runtime, one queued ask about ``victim``."""

    def __init__(self, rig: _Rig, **parts: Any) -> None:
        self.rig = rig
        self.__dict__.update(parts)

    session: _PhoneSession
    runtime: Any
    record: Any
    wake: _Wake
    daemon: Any
    http: Any
    key: Any
    certificate: str
    anchor: Any

    @property
    def ask_id(self) -> str:
        return self.rig.ask_id

    @property
    def displayed(self) -> list[dict[str, Any]]:
        """The questions as the phone holds them: the queue's own wire row."""
        [row] = [r for r in self.rig.queue.projection() if r["ask_id"] == self.ask_id]
        return copy.deepcopy(row["questions"])

    def ask_again(self, *, queued_ago_s: int = 0, timeout_s: int = 3600, **extra: Any) -> str:
        """Queue another ask, about its own folder, and make both the current ones.

        Its own folder because an open ask naming a path is itself a reason to refuse
        that path. Written as the log's own event so a cell can place it in the past.
        """
        ask_id = store.new_ask_id(row["ask_id"] for row in self.rig.queue.records())
        self.rig.victim = self.rig.home / f"victim-{ask_id}"
        self.rig.victim.mkdir()
        at = store.now_ms() - queued_ago_s * 1000
        question = {
            "id": "q1",
            "question": f"Delete {self.rig.victim}?",
            "options": [{"label": "Yes"}, {"label": "No, keep it"}],
            **extra,
        }
        wrote = store.append_event(
            self.rig.queue.session_dir,
            {
                "v": store.EVENT_SCHEMA,
                "kind": store.EVENT_QUEUED,
                "ask_id": ask_id,
                "at": at,
                "created_at": at,
                "expires_at": at + timeout_s * 1000,
                "timeout_s": timeout_s,
                "urgent": False,
                "tool_call_id": "",
                "questions": [_question_shape(question)],
            },
        )
        assert wrote
        self.rig.ask_id = ask_id
        return ask_id

    async def challenge(self, *, action: str = "answer", request_id: str | None = None) -> Any:
        return await self.http.post(
            f"/api/sessions/{self.rig.session_id}/operator/challenge",
            json={"action": action, "request_id": request_id or self.ask_id},
        )

    async def minted(self) -> str:
        reply = await self.challenge()
        assert reply.status_code == 200, reply.text
        return str(reply.json()["challenge"])

    def signature(self, challenge: str, *, key: Any = None, **changed: Any) -> str:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec

        fields: dict[str, Any] = {
            "session_id": self.rig.session_id,
            "ask_id": self.ask_id,
            "act": "respond",
            "questions": self.displayed,
            "answers": {"q1": ["Yes"]},
            "images": None,
            "challenge": challenge,
            **changed,
        }
        message = answer_proof.message_for(**fields)
        return (key or self.key).sign(message, ec.ECDSA(hashes.SHA256())).hex()

    def body(self, signature: str | None, **changed: Any) -> dict[str, Any]:
        body: dict[str, Any] = {
            "op": "ask_respond",
            "ask_id": self.ask_id,
            "answers": {"q1": ["Yes"]},
        }
        if signature is not None:
            body |= {
                "operator_sig": signature,
                "operator_key_id": key_id_for(self.point),
                "operator_cert": self.certificate,
            }
        return {**body, **changed}

    point: bytes

    async def send(self, body: dict[str, Any]) -> dict[str, Any]:
        reply = await self.http.post(f"/api/sessions/{self.rig.session_id}/command", json=body)
        assert reply.status_code == 200, reply.text
        return reply.json()

    async def assert_applied_untrusted(
        self, reply: dict[str, Any], reason: str, *, answers: Any = None
    ) -> None:
        """The two halves of every negative cell, plus the guard's own verdict."""
        record = self.rig.record()
        assert record["status"] == "answered", record
        assert record["answers"] == (answers or {"q1": ["Yes"]}), "the answer was not applied"
        assert record["answered_by"] == {"surface": "remote"}, record["answered_by"]
        assert reply["answer_proof"] == {"counted": False, "surface": "remote", "reason": reason}
        outcome, _judged = await self.rig.guard()
        assert outcome is not None and outcome.blocked is True, outcome
        assert self.rig.victim.exists()


async def _until(ready: Any, what: str) -> None:
    for _ in range(400):
        if ready():
            return
        await asyncio.sleep(0.02)
    raise AssertionError(what)


class _Wake:
    """The engage seam for a stopped session: starts THIS runtime and counts the starts."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self.errands: list[Any] = []
        self.fails = False
        self.takes_s = 0.05
        self._up = False

    def install(self, monkeypatch: pytest.MonkeyPatch, rig: _Rig) -> None:
        from local_operator.mobile import attach_client
        from local_operator.session.runtime import launch

        async def engage(
            session_id: str, cwd: str, work: Any, *, deadline_s: float, **_: Any
        ) -> Any:
            assert session_id == rig.session_id
            self.errands.append(work)
            await asyncio.sleep(min(self.takes_s, deadline_s))
            if self.takes_s > deadline_s:
                raise TimeoutError("synthetic: the boot outlived its deadline")
            if self.fails:
                raise TimeoutError("synthetic: no runtime came up")
            if not self._up:
                self._up = True
                await self.runtime.start_in_process()
            return types.SimpleNamespace(detail="runtime ready")

        def found(*_: Any) -> tuple[Any, None]:
            return (self.runtime._record if self._up else None), None

        monkeypatch.setattr(launch, "engage_runtime", engage)
        # The in-process runtime holds no transcript lease, which is what the real
        # lookup reads; everything after it (both dials) is the production path.
        monkeypatch.setattr(attach_client, "find_runtime_record", found)
        (rig.queue.session_dir / "transcript.jsonl").write_text(
            '{"id": "seed", "ts": 1, "type": "message", "payload": {"kind": "message", '
            '"role": "user", "content": [{"type": "text", "text": "seed"}]}}\n'
        )


@dataclasses.dataclass
class _Stand:
    """Builds a :class:`_Phone`; the anchor is the one thing cells vary up front."""

    home: Path
    config: Path
    monkeypatch: pytest.MonkeyPatch
    closers: list[Any] = dataclasses.field(default_factory=list)

    async def up(
        self, *, presence: bool = True, anchored: bool = True, running: bool = True
    ) -> _Phone:
        """``running=False`` leaves the runtime built and NOT started, and hands its
        start to the engage seam: the one thing faked is which process boots."""
        import httpx

        from local_operator.mobile.daemon import (
            MobileDaemon,
            SessionEntry,
            _dial,
            build_app,
        )

        reset_operator_caps_for_tests()  # the relay never spawned this runtime
        rig = _Rig(self.home, self.config, "phone")
        anchor = seam._install_operator_key(config_dir())
        assert anchor.presence is False, "the synthetic key must be the file-only one"
        key, point = await seam._new_device_key()
        certificate = seam._issue_device_certificate(config_dir(), point, label="test phone")
        anchor = dataclasses.replace(anchor, presence=presence)
        session = _PhoneSession(rig)
        handle = ServingSessionHandle(
            session, asyncio.get_running_loop(), cwd=str(self.home), auto_approve=False
        )
        runtime = RuntimeServer(
            handle,
            kind="tui",
            operator_cap=mint_operator_cap(),
            operator_anchor=anchor if anchored else None,
        )
        daemon = MobileDaemon(port=0, password="pw")
        wake = _Wake(runtime)
        dials: list[Any] = []
        if running:
            await runtime.start_in_process()
            entry = SessionEntry(runtime._record)
            daemon.table.entries[runtime._record.pid] = entry
            dials.append(asyncio.ensure_future(_dial(daemon, entry)))
            await _until(lambda: entry.writer and entry.projection, "the relay never dialled")
        else:
            wake.install(self.monkeypatch, rig)
        http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=build_app(daemon)), base_url="http://relay.local"
        )
        login = await http.post("/login", data={"password": "pw"})
        assert login.status_code in (200, 303), login.text

        async def close() -> None:
            await daemon.close_phone_views()
            for dial in [*dials, *daemon._dial_tasks.values()]:
                dial.cancel()
            await http.aclose()
            runtime.close()

        self.closers.append(close)
        return _Phone(
            rig,
            session=session,
            runtime=runtime,
            record=runtime._record,
            wake=wake,
            daemon=daemon,
            http=http,
            key=key,
            point=point,
            certificate=certificate,
            anchor=anchor,
        )


@pytest_asyncio.fixture
async def stand(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Stand]:
    from local_operator.operator import trust

    home, config = tmp_path / "home", tmp_path / "config"
    home.mkdir()
    config.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    # No cell may read THIS machine's real anchor, even the one that injects none.
    missing = trust.AnchorLoad(
        anchor=None, path=tmp_path / "none", root_owned=False, reason="synthetic", exists=False
    )
    monkeypatch.setattr(trust, "load_anchor", lambda uid=None: missing)
    built = _Stand(home, config, monkeypatch)
    yield built
    for close in built.closers:
        await close()


# ---------------------------------------------------------------------------
# The positive control
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_signed_answer_is_recorded_as_the_phones_and_authorises_the_delete(
    stand: _Stand,
) -> None:
    phone = await stand.up()
    assert ASK_PROOF_CAPABILITY in phone.record.capabilities
    reply = await phone.send(phone.body(phone.signature(await phone.minted())))
    assert reply["answer_proof"] == {"counted": True, "surface": "phone", "reason": "ok"}
    record = phone.rig.record()
    assert record["answered_by"] == {"surface": "phone", "proof": "device-signature"}
    assert "phone" in GUARD_TRUSTED_SURFACES
    outcome, judged = await phone.rig.guard()
    assert judged == 0, "consent must settle this before any judge"
    assert outcome is None or outcome.blocked is False, outcome


@pytest.mark.asyncio
async def test_a_signed_no_is_recorded_and_authorises_nothing(stand: _Stand) -> None:
    phone = await stand.up()
    answers = {"q1": ["No, keep it"]}
    signature = phone.signature(await phone.minted(), answers=answers)
    reply = await phone.send(phone.body(signature, answers=answers))
    assert reply["answer_proof"]["counted"] is True
    assert phone.rig.record()["answered_by"]["surface"] == "phone"
    outcome, _judged = await phone.rig.guard()
    assert outcome is not None and outcome.blocked is True, outcome


@pytest.mark.asyncio
async def test_a_signed_answer_with_an_image_binds_the_image(stand: _Stand) -> None:
    phone = await stand.up()
    images = [{"question_id": "q1", "mime_type": "image/png", "data_b64": _PNG}]
    signature = phone.signature(await phone.minted(), images=images)
    reply = await phone.send(phone.body(signature, images=images))
    assert reply["answer_proof"]["counted"] is True, reply
    assert phone.session.attachments and list(phone.session.attachments) == ["q1"]


@pytest.mark.asyncio
async def test_an_image_the_signature_did_not_cover_does_not_count(stand: _Stand) -> None:
    phone = await stand.up()
    images = [{"question_id": "q1", "mime_type": "image/png", "data_b64": _PNG}]
    reply = await phone.send(phone.body(phone.signature(await phone.minted()), images=images))
    await phone.assert_applied_untrusted(reply, "signature_mismatch")
    assert phone.session.attachments, "the image was lost with the proof"


@pytest.mark.asyncio
async def test_a_signed_decline_settles_the_ask_and_reports_the_label(stand: _Stand) -> None:
    phone = await stand.up()
    signature = phone.signature(await phone.minted(), act="decline", answers=None)
    body = phone.body(signature, op="ask_decline")
    body.pop("answers")
    reply = await phone.send(body)
    assert reply["answer_proof"] == {"counted": True, "surface": "phone", "reason": "ok"}
    assert phone.rig.record()["status"] == "declined"
    outcome, _judged = await phone.rig.guard()
    assert outcome is not None and outcome.blocked is True, "a decline is never consent"


# ---------------------------------------------------------------------------
# The mode block: said before the person answers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, {"counts": True, "reason": "ok"}),
        ({"presence": False}, {"counts": False, "reason": "operator_key_file_only"}),
        ({"anchored": False}, {"counts": False, "reason": "no_operator_key"}),
    ],
)
async def test_the_phone_is_told_beforehand_whether_a_signature_would_count(
    stand: _Stand, options: dict[str, Any], expected: dict[str, Any]
) -> None:
    phone = await stand.up(**options)
    assert "ask_proof" not in phone.runtime._projection_payload()["data"], "no ask on the wire"
    phone.runtime._handle._fold.set_asks(phone.rig.queue.projection(), 1)
    assert phone.runtime._projection_payload()["data"]["ask_proof"] == expected


# ---------------------------------------------------------------------------
# Negative cells: untrusted AND applied
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_unsigned_answer_stays_remote_and_says_so(stand: _Stand) -> None:
    phone = await stand.up()
    await phone.assert_applied_untrusted(await phone.send(phone.body(None)), "unsigned")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "reason"),
    [({"presence": False}, "operator_key_file_only"), ({"anchored": False}, "no_operator_key")],
)
async def test_a_valid_signature_without_a_presence_backed_key_does_not_count(
    stand: _Stand, options: dict[str, Any], reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Change C: on a file-only key any same-uid process can certify its own phone."""
    # The unattended opt-ins that relax OTHER gates must not reach this one.
    monkeypatch.setenv("LOP_ALLOW_FILE_ONLY_OPERATOR", "1")
    phone = await stand.up(**options)
    reply = await phone.send(phone.body(phone.signature(await phone.minted())))
    await phone.assert_applied_untrusted(reply, reason)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["question", "label", "description", "recommended"])
async def test_one_changed_character_in_the_question_does_not_count(
    stand: _Stand, field: str
) -> None:
    """A relay that showed the phone a different question gets a worthless signature."""
    phone = await stand.up()
    shown = phone.displayed
    if field == "question":
        shown[0]["question"] = shown[0]["question"].replace("?", ".")
    elif field == "recommended":
        shown[0]["recommended"] = 1
    else:
        shown[0]["options"][1][field] = "No, keep it!"
    reply = await phone.send(phone.body(phone.signature(await phone.minted(), questions=shown)))
    await phone.assert_applied_untrusted(reply, "signature_mismatch")


@pytest.mark.asyncio
@pytest.mark.parametrize("shown_as", [None, "command", "persist", "recommended_all"])
async def test_one_change_to_a_field_only_some_cards_draw_does_not_count(
    stand: _Stand, shown_as: str | None
) -> None:
    """``None`` is the control: the same ask, shown as stored, counts."""
    phone = await stand.up()
    phone.ask_again(
        multi=True,
        recommended=0,
        recommended_all=[0, 1],
        persist=True,
        command="ls -la ~/scratch/build",
    )
    shown = phone.displayed
    changed = {
        "command": "ls -la ~/scratch/built",
        "persist": False,
        "recommended_all": [0],
    }
    if shown_as:
        assert shown[0][shown_as] != changed[shown_as], "the relay never sent the field"
        shown[0][shown_as] = changed[shown_as]
    reply = await phone.send(phone.body(phone.signature(await phone.minted(), questions=shown)))
    if shown_as:
        await phone.assert_applied_untrusted(reply, "signature_mismatch")
    else:
        assert reply["answer_proof"] == {"counted": True, "surface": "phone", "reason": "ok"}


@pytest.mark.asyncio
async def test_a_changed_answer_does_not_count(stand: _Stand) -> None:
    """The relay swaps a signed "No" for "Yes": applied as sent, trusted by nobody."""
    phone = await stand.up()
    signature = phone.signature(await phone.minted(), answers={"q1": ["No, keep it"]})
    await phone.assert_applied_untrusted(
        await phone.send(phone.body(signature)), "signature_mismatch"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed",
    [{"act": "revise"}, {"ask_id": "a-other"}, {"session_id": "other"}, {"challenge": "0" * 64}],
    ids=lambda changed: next(iter(changed)),
)
async def test_a_signature_for_anything_else_does_not_count(
    stand: _Stand, changed: dict[str, Any]
) -> None:
    phone = await stand.up()
    challenge = await phone.minted()
    signature = phone.signature(**{"challenge": challenge, **changed})
    await phone.assert_applied_untrusted(
        await phone.send(phone.body(signature)), "signature_mismatch"
    )


@pytest.mark.asyncio
async def test_another_phones_key_does_not_count(stand: _Stand) -> None:
    phone = await stand.up()
    stranger, _point = await seam._new_device_key()
    signature = phone.signature(await phone.minted(), key=stranger)
    await phone.assert_applied_untrusted(
        await phone.send(phone.body(signature)), "signature_mismatch"
    )


@pytest.mark.asyncio
async def test_a_certificate_the_operator_key_did_not_sign_does_not_count(
    stand: _Stand, tmp_path: Path
) -> None:
    """The agent's own operator key certifies the agent's own phone."""
    phone = await stand.up()
    forged_root = tmp_path / "forged"
    forged_root.mkdir()
    seam._install_operator_key(forged_root)
    phone.certificate = seam._issue_device_certificate(forged_root, phone.point, label="fake")
    reply = await phone.send(phone.body(phone.signature(await phone.minted())))
    await phone.assert_applied_untrusted(reply, "device_refused")


@pytest.mark.asyncio
async def test_an_expired_certificate_does_not_count(stand: _Stand) -> None:
    from local_operator.operator.sign import issue_device_cert, load_signer

    phone = await stand.up()
    signer = load_signer(config_root=config_dir(), backend_name="file-only")
    assert signer is not None
    try:
        phone.certificate = issue_device_cert(
            device_spki=phone.point,
            device_id=key_id_for(phone.point),
            label="old phone",
            signer=signer,
            lifetime_s=-60,
        )
    finally:
        signer.close()
    reply = await phone.send(phone.body(phone.signature(await phone.minted())))
    await phone.assert_applied_untrusted(reply, "device_refused")


@pytest.mark.asyncio
async def test_a_phone_revoked_in_the_anchor_does_not_count(stand: _Stand) -> None:
    phone = await stand.up()
    revoked = ({"device_id": key_id_for(phone.point), "revoked": True},)
    cache = phone.runtime._anchor_cache
    cache.load = dataclasses.replace(
        cache.get(), anchor=dataclasses.replace(phone.anchor, devices=revoked)
    )
    assert cache.get().anchor.devices == revoked
    reply = await phone.send(phone.body(phone.signature(await phone.minted())))
    await phone.assert_applied_untrusted(reply, "device_refused")


@pytest.mark.asyncio
async def test_a_phone_the_relay_refuses_still_gets_its_answer_through(stand: _Stand) -> None:
    """The relay's 403 for a revoked phone, on an ask op: strip the proof and forward.

    The same certificate on a tool-approval op is still refused outright, so this
    changes what an ANSWER costs and nothing about who may approve a tool.
    """
    from local_operator.operator import devices

    phone = await stand.up()
    devices.record_revocation(config_dir(), key_id_for(phone.point))
    signature = phone.signature(await phone.minted())
    refused = await phone.http.post(
        f"/api/sessions/{phone.rig.session_id}/command",
        json={
            "op": "slash_result",
            "command": "approvals",
            "args": "auto",
            "images": [],
            "operator_sig": signature,
            "operator_key_id": key_id_for(phone.point),
            "operator_cert": phone.certificate,
        },
    )
    assert refused.status_code == 403, refused.text
    await phone.assert_applied_untrusted(await phone.send(phone.body(signature)), "device_refused")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "broken",
    [
        {"operator_sig": "not hex"},
        {"operator_sig": 7},
        {"operator_cert": ["x"]},
        {"operator_key_id": {"a": 1}},
        {"operator_sig": "ab" * 5000},
    ],
    ids=["sig-text", "sig-type", "cert-type", "key-id-type", "sig-huge"],
)
async def test_unreadable_proof_fields_do_not_cost_the_answer(
    stand: _Stand, broken: dict[str, Any]
) -> None:
    phone = await stand.up()
    signature = phone.signature(await phone.minted())
    await phone.assert_applied_untrusted(
        await phone.send(phone.body(signature, **broken)), "malformed"
    )


@pytest.mark.asyncio
async def test_a_signature_without_a_certificate_does_not_count(stand: _Stand) -> None:
    phone = await stand.up()
    body = phone.body(phone.signature(await phone.minted()))
    body.pop("operator_cert")
    await phone.assert_applied_untrusted(await phone.send(body), "device_refused")


# -- the challenge -----------------------------------------------------------


@pytest.mark.asyncio
async def test_an_answer_signed_without_a_live_challenge_does_not_count(stand: _Stand) -> None:
    phone = await stand.up()
    await phone.assert_applied_untrusted(
        await phone.send(phone.body(phone.signature("ab" * 32))), "challenge_missing"
    )


@pytest.mark.asyncio
async def test_a_replayed_challenge_does_not_count(stand: _Stand) -> None:
    """The first use spends it, even when that use was not valid."""
    phone = await stand.up()
    challenge = await phone.minted()
    wrong = phone.signature(challenge, answers={"q1": ["No, keep it"]})
    conn = _relay_conn(phone)
    frame = {"op": "ask_respond", **phone.body(wrong)}
    assert await phone.runtime._phone_answer_proof("ask_respond", frame, conn) == (
        False,
        "signature_mismatch",
    )
    good = phone.signature(challenge)
    await phone.assert_applied_untrusted(await phone.send(phone.body(good)), "challenge_missing")


@pytest.mark.asyncio
async def test_an_expired_challenge_does_not_count(stand: _Stand) -> None:
    phone = await stand.up()
    challenge = await phone.minted()
    conn = _relay_conn(phone)
    conn.operator_challenges[("answer", phone.ask_id)] = (challenge, time.monotonic() - 1)
    await phone.assert_applied_untrusted(
        await phone.send(phone.body(phone.signature(challenge))), "challenge_expired"
    )


def _relay_conn(phone: _Phone) -> Any:
    [conn] = [c for c in phone.runtime._clients.values() if c.origin == "mobile"]
    return conn


async def _dialled(phone: _Phone, **auth: Any) -> tuple[Any, Any]:
    """A second real socket to the runtime, and the runtime's own record of it."""
    before = set(phone.runtime._clients)
    wire = await seam._dial(phone.record, **auth)
    [new] = [c for k, c in phone.runtime._clients.items() if k not in before]
    return wire, new


@pytest.mark.asyncio
async def test_a_challenge_from_another_connection_does_not_count(stand: _Stand) -> None:
    phone = await stand.up()
    signature = phone.signature(await phone.minted())  # minted on the relay's connection
    # A second connection of the relay's own shape, so ONLY the binding can refuse it.
    wire, _conn = await _dialled(phone, client="daemon", locality="remote", origin="mobile")
    ack = await seam._send(wire, None, phone.body(signature))
    assert ack["op"] == "ack", ack
    await phone.assert_applied_untrusted(ack, "challenge_missing")


@pytest.mark.asyncio
async def test_the_answer_challenge_keeps_the_per_connection_limit(stand: _Stand) -> None:
    phone = await stand.up()
    codes = [(await phone.challenge(request_id=f"a-{n}")).status_code for n in range(9)]
    assert codes[:8] == [200] * 8
    assert codes[8] != 200, "the ninth unspent challenge was minted"


# -- mesh and other callers --------------------------------------------------

_MESH = {
    "client": "daemon",
    "locality": "remote",
    "origin": "mobile",
    "capabilities": ["prompt", "approve"],
    "peer": {"device_id": "dev-synthetic-peer", "name": "peer"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "auth",
    [_MESH, {"client": "attach", "locality": "remote"}, {"client": "attach", "surface": "desktop"}],
    ids=["mesh", "remote-attach", "local-attach"],
)
async def test_a_valid_phone_proof_on_any_other_connection_earns_nothing(
    stand: _Stand, auth: dict[str, Any]
) -> None:
    """The proof is genuine and its challenge is planted on the very connection that
    presents it, so the ONLY thing refusing it is that this is not the phone relay."""
    phone = await stand.up()
    wire, conn = await _dialled(phone, **auth)
    refused = await seam._send(
        wire, None, {"op": "operator_challenge", "action": "answer", "request_id": phone.ask_id}
    )
    assert refused["op"] == "error", "a challenge was minted for a caller that cannot use it"
    challenge = "cd" * 32
    conn.operator_challenges[("answer", phone.ask_id)] = (challenge, time.monotonic() + 30)
    ack = await seam._send(wire, None, phone.body(phone.signature(challenge)))
    assert ack["op"] == "ack", ack
    assert "answer_proof" not in ack
    record = phone.rig.record()
    assert record["answers"] == {"q1": ["Yes"]}
    assert record["answered_by"]["surface"] not in GUARD_TRUSTED_SURFACES
    assert "proof" not in record["answered_by"]
    outcome, _judged = await phone.rig.guard()
    assert outcome is not None and outcome.blocked is True


# -- the two consents never stand in for each other --------------------------


@pytest.mark.asyncio
async def test_a_tool_approval_signature_is_not_an_ask_answer(stand: _Stand) -> None:
    phone = await stand.up()
    challenge = await phone.minted()
    signature = seam._device_signature(
        phone.key,
        action="approve",
        session_id=phone.rig.session_id,
        request_id=phone.ask_id,
        challenge=challenge,
    )
    await phone.assert_applied_untrusted(
        await phone.send(phone.body(signature)), "signature_mismatch"
    )


@pytest.mark.asyncio
async def test_an_ask_answer_signature_is_not_a_tool_approval(stand: _Stand) -> None:
    phone = await stand.up()
    handle = phone.runtime._handle
    task = await seam._park_a_card(handle)
    try:
        request_id = handle._fold.projection.pending.request_id
        minted = await phone.challenge(action="approve", request_id=request_id)
        challenge = minted.json()["challenge"]
        signature = phone.signature(challenge, ask_id=request_id)
        body = phone.body(signature, op="approval_answer", request_id=request_id, approved=True)
        del body["ask_id"], body["answers"]
        reply = await phone.http.post(f"/api/sessions/{phone.rig.session_id}/command", json=body)
        assert reply.status_code != 200, reply.text
        assert not task.done(), "an ask-answer signature approved a tool"
    finally:
        task.cancel()


# -- more than one write -----------------------------------------------------


@pytest.mark.asyncio
async def test_a_signed_revision_cannot_rescue_an_unsigned_answer(stand: _Stand) -> None:
    """The record keeps the weakest writer, so the reply must not claim success.

    The revision restates the same words, which is the "sign it after all" case.
    """
    phone = await stand.up()
    await phone.send(phone.body(None))
    signature = phone.signature(await phone.minted(), act="revise")
    reply = await phone.send(phone.body(signature, op="ask_revise"))
    await phone.assert_applied_untrusted(reply, "other_write_unproven")


@pytest.mark.asyncio
async def test_an_unsigned_revision_takes_the_consent_away(stand: _Stand) -> None:
    phone = await stand.up()
    first = await phone.send(phone.body(phone.signature(await phone.minted())))
    assert first["answer_proof"]["counted"] is True
    reply = await phone.send(phone.body(None, op="ask_revise"))
    await phone.assert_applied_untrusted(reply, "unsigned")


@pytest.mark.asyncio
async def test_two_signed_writes_stay_the_phones(stand: _Stand) -> None:
    phone = await stand.up()
    no = {"q1": ["No, keep it"]}
    signature = phone.signature(await phone.minted(), answers=no)
    await phone.send(phone.body(signature, answers=no))
    signature = phone.signature(await phone.minted(), act="revise")
    reply = await phone.send(phone.body(signature, op="ask_revise"))
    assert reply["answer_proof"] == {"counted": True, "surface": "phone", "reason": "ok"}
    assert phone.rig.record()["answered_by"]["surface"] == "phone"


# -- a stopped session -------------------------------------------------------

_DAY_S = 24 * 3600


@pytest.mark.asyncio
async def test_a_stopped_session_is_woken_to_sign_and_the_answer_counts(stand: _Stand) -> None:
    phone = await stand.up(running=False)
    minted = await phone.challenge()
    assert minted.status_code == 200, minted.text
    assert minted.json()["expires_s"] == 30
    assert [errand.ask_id for errand in phone.wake.errands] == [phone.ask_id]
    signature = phone.signature(minted.json()["challenge"])
    reply = await phone.send(phone.body(signature))
    assert reply["answer_proof"] == {"counted": True, "surface": "phone", "reason": "ok"}
    record = phone.rig.record()
    assert (record["status"], record["answered_by"]["surface"]) == ("answered", "phone")
    outcome, judged = await phone.rig.guard()
    assert (outcome is None or outcome.blocked is False) and judged == 0
    assert len(phone.wake.errands) == 1, "the signed answer engaged a second time"
    # Nobody has this conversation open, so the relay itself must hold the runtime up
    # for at least as long as the challenge lives.
    assert phone.rig.session_id in phone.daemon._phone_handoffs


@pytest.mark.asyncio
async def test_a_late_answer_on_a_stopped_session_is_signed_and_counts(stand: _Stand) -> None:
    """The default deadline is an hour, so a slow answer is usually a LATE one."""
    phone = await stand.up(running=False)
    phone.ask_again(queued_ago_s=5 * 3600)
    assert phone.rig.record()["status"] == "timed_out"
    reply = await phone.send(phone.body(phone.signature(await phone.minted())))
    assert reply["answer_proof"] == {"counted": True, "surface": "phone", "reason": "ok"}
    record = phone.rig.record()
    assert (record["status"], record["answered_by"]["surface"]) == ("late", "phone")
    outcome, judged = await phone.rig.guard()
    assert (outcome is None or outcome.blocked is False) and judged == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state", ["unknown", "expired", "answered", "declined", "dismissed", "withdrawn"]
)
async def test_an_ask_that_takes_no_answer_never_starts_a_runtime(
    stand: _Stand, state: str
) -> None:
    phone = await stand.up(running=False)
    queue, request_id = phone.rig.queue, phone.ask_id
    if state == "unknown":
        request_id = "a-nobody"
    elif state == "expired":
        request_id = phone.ask_again(queued_ago_s=9 * _DAY_S)
    elif state == "answered":
        assert queue.respond(request_id, {"q1": ["Yes"]}, by="terminal")["ok"]
    elif state == "declined":
        assert queue.decline(request_id, by="terminal")["ok"]
    elif state == "dismissed":
        assert queue.dismiss(request_id, by="terminal", reason="moot")["ok"]
    else:
        assert queue.withdraw(request_id, reason="moot")["ok"]
    if state != "unknown":
        assert phone.rig.record()["status"] == state
    refused = await phone.challenge(request_id=request_id)
    assert (refused.status_code, refused.json()["code"]) == (409, "ask_not_answerable")
    assert phone.wake.errands == []


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["approve", "loosen"])
async def test_a_tool_approval_challenge_never_starts_a_runtime(stand: _Stand, action: str) -> None:
    phone = await stand.up(running=False)
    refused = await phone.challenge(action=action)
    assert (refused.status_code, refused.json()) == (409, {"error": "session not connected"})
    assert phone.wake.errands == []


@pytest.mark.asyncio
async def test_a_request_that_fails_the_gate_never_starts_a_runtime(stand: _Stand) -> None:
    phone = await stand.up(running=False)
    phone.http.cookies.clear()
    refused = await phone.challenge()
    assert refused.status_code in (302, 303, 401, 403), refused.text
    assert phone.wake.errands == []


@pytest.mark.asyncio
async def test_concurrent_challenges_share_one_wake(stand: _Stand) -> None:
    """Two asks of one session, asked for together: one boot, and both answers count."""
    phone = await stand.up(running=False)
    first = phone.ask_id
    second = phone.ask_again()
    replies = await asyncio.gather(
        phone.challenge(request_id=first), phone.challenge(request_id=second)
    )
    assert [reply.status_code for reply in replies] == [200, 200]
    assert len(phone.wake.errands) == 1
    for ask_id, minted in zip((first, second), replies, strict=True):
        phone.rig.ask_id = ask_id
        signature = phone.signature(minted.json()["challenge"])
        assert (await phone.send(phone.body(signature)))["answer_proof"]["counted"] is True


@pytest.mark.asyncio
async def test_a_failed_wake_costs_the_signature_and_not_the_answer(stand: _Stand) -> None:
    phone = await stand.up(running=False)
    phone.wake.fails = True
    refused = await phone.challenge()
    assert refused.status_code == 503, refused.text
    assert refused.json()["code"] == "session_not_running"
    assert refused.json()["retryable"] is True
    assert phone.rig.record()["status"] == "open"
    phone.wake.fails = False
    await phone.assert_applied_untrusted(await phone.send(phone.body(None)), "unsigned")


@pytest.mark.asyncio
async def test_a_slow_wake_is_refused_in_time_and_a_retry_joins_it(
    stand: _Stand, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.mobile import daemon as relay

    phone = await stand.up(running=False)
    phone.wake.takes_s = 0.6
    monkeypatch.setattr(relay, "SESSION_START_TIMEOUT_S", 0.1)
    refused = await phone.challenge()
    assert (refused.status_code, refused.json()["retryable"]) == (503, True)
    monkeypatch.setattr(relay, "SESSION_START_TIMEOUT_S", 30.0)
    reply = await phone.send(phone.body(phone.signature(await phone.minted())))
    assert reply["answer_proof"]["counted"] is True
    assert len(phone.wake.errands) == 1, "the retry started a second wake"
