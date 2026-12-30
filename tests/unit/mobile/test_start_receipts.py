"""Creation retries exercise the real authenticated HTTP route and disk receipts.

Only child construction and owner discovery are controlled: no live runtime,
credential, transcript or operator session store participates. The rules pinned
here are the ones that fail silently and cost a second conversation:

* one key mints one durable identity, including across a lost response, a
  daemon restart and a cancelled request;
* a replay reconciles the CURRENT owner of that identity — a recorded pid is
  history the OS may have recycled, so it is never answered back;
* uncertainty holds the exact SID (typed refusal) instead of minting a new one;
* refusals (auth, origin, mismatch, capacity, corrupt store) happen before any
  side effect;
* an unkeyed caller keeps the shipped behaviour and never touches the store.
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import uuid
from pathlib import Path

# ``httpx2`` under the familiar name, as tests/unit/mcp/test_grant_diagnostics.py does:
# Starlette's ``TestClient`` is built on ``httpx2``, so one ``Response`` type covers
# both the TestClient cells and the streamed ``ASGITransport`` cells.
import httpx2 as httpx
import pytest
from starlette.testclient import TestClient

from local_operator.mobile import attach_client
from local_operator.mobile.daemon import MobileDaemon, build_app
from local_operator.mobile.start_receipts import (
    MAX_FIELD_CHARS,
    RECEIPTS_NAME,
    START_BODY_MAX_BYTES,
    StartReceipts,
    canonical_request,
)

KEY = "1a2b3c4d-1111-4222-8333-444455556666"
SID = "abcdef123456"


# --------------------------------------------------------------------------
# Rig: real app, isolated roots, recorded spawn seam
# --------------------------------------------------------------------------


class Rig:
    def __init__(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, capacity: int | None = None
    ):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
        self.root = tmp_path / "config"
        self.daemon = MobileDaemon(port=0, password="fixture-password")
        if capacity is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            self.daemon._start_receipts = StartReceipts(self.root, capacity=capacity)
        self.spawns: list[tuple[str, str | None, str | None, str | None]] = []
        # The birth level each spawn received, index-aligned with ``spawns``;
        # a separate list so every existing cell's 4-tuple assertions stand.
        self.efforts: list[str | None] = []
        self.calls = 0

        async def spawn(cwd, provider=None, model_id=None, resume=None, effort=None):
            self.calls += 1
            self.spawns.append((cwd, provider, model_id, resume))
            self.efforts.append(effort)
            return 970123

        monkeypatch.setattr(self.daemon, "spawn_session", spawn)
        self.client = TestClient(build_app(self.daemon), follow_redirects=False)
        assert self.client.post("/login", data={"password": "fixture-password"}).status_code == 303

    @property
    def receipts_path(self) -> Path:
        return self.root / RECEIPTS_NAME

    def start(self, body: dict[str, object], **kwargs):
        return self.client.post("/api/sessions/start", json=body, **kwargs)

    def rows(self) -> list[tuple[str, str, str, str | None]]:
        """Read the journal WITHOUT creating it: a stray 0-byte file would make
        the daemon's own O_EXCL creation path see an uninitialised store."""
        if not self.receipts_path.exists():
            return []
        connection = sqlite3.connect(f"file:{self.receipts_path}?mode=ro", uri=True)
        try:
            return connection.execute(
                "SELECT request_id, resolved, session_id, result FROM receipts"
            ).fetchall()
        except sqlite3.Error:
            return []
        finally:
            connection.close()


def completed(row: tuple[str, str, str, str | None]) -> dict[str, object]:
    """The recorded completion of one receipt row; ``result`` is NULL until the
    start completes, so a cell reading it asserts completion first."""
    result = row[3]
    assert result is not None, f"receipt {row[0]} has no recorded completion"
    return json.loads(result)


def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, capacity: int | None = None) -> Rig:
    return Rig(tmp_path, monkeypatch, capacity=capacity)


def spawn_adapter(daemon: MobileDaemon):
    """The route's own two-argument seam, spelled once for direct-start cells.

    ``StartReceipts.start`` hands an adapter the caller's resolved pair and the
    freshly minted SID, exactly as the route does; the daemon method itself takes
    positional provider/model/resume. Keeping one adapter stops a cell from
    silently calling ``spawn(dict, sid)`` as ``cwd=dict, provider=sid``, which
    would exercise nothing the route does.
    """

    async def spawn(chosen, sid):
        return await daemon.spawn_session(
            chosen["cwd"], provider=chosen["provider"], model_id=chosen["model_id"], resume=sid
        )

    return spawn


def body(**over: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "create_request_id": KEY,
        "cwd": "~",
        "provider": "openai",
        "model_id": "fixture-model",
    }
    payload.update(over)
    return payload


# --------------------------------------------------------------------------
# Idempotent creation and replay
# --------------------------------------------------------------------------


def test_same_creation_key_never_mints_a_second_session(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    first = r.start(body())
    sid = first.json()["session_id"]

    async def owner(session_id):
        assert session_id == sid
        return 970123

    monkeypatch.setattr(r.daemon, "recover_started_session", owner)
    second = r.start(body())
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert r.calls == 1
    assert r.spawns[0][3] == sid
    assert len(r.rows()) == 1


def test_concurrent_requests_for_one_key_coalesce(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    gate = asyncio.Event()
    original = r.daemon.spawn_session

    async def blocking(*args, **kwargs):
        await gate.wait()
        return await original(*args, **kwargs)

    monkeypatch.setattr(r.daemon, "spawn_session", blocking)
    receipts = StartReceipts(r.root)
    r.daemon._start_receipts = receipts

    def resolve() -> dict[str, str]:
        return {"cwd": "/synthetic", "provider": "openai", "model_id": "fixture-model"}

    async def settle(predicate):
        """Deadline-bounded wait: an indefinite loop would hang the suite the
        moment a claim silently failed to commit instead of reporting it."""
        for _ in range(400):
            if predicate():
                return
            await asyncio.sleep(0.01)
        raise AssertionError("condition never became true")

    async def scenario():
        first = asyncio.create_task(
            receipts.start(
                body(), resolve, spawn_adapter(r.daemon), r.daemon.recover_started_session
            )
        )
        await settle(lambda: bool(r.rows()))
        second = asyncio.create_task(
            receipts.start(
                body(), resolve, spawn_adapter(r.daemon), r.daemon.recover_started_session
            )
        )
        await asyncio.sleep(0.05)
        gate.set()
        return await asyncio.gather(first, second)

    answers = asyncio.run(scenario())
    assert answers[0] == answers[1]
    assert r.calls == 1


def test_lost_response_retry_replays_the_exact_session(tmp_path, monkeypatch):
    """The proxy drops the ack: the claim is on disk and the retry must reuse it."""
    r = rig(tmp_path, monkeypatch)
    original = r.daemon.spawn_session

    async def dies_after_claim(cwd, provider=None, model_id=None, resume=None, effort=None):
        raise ConnectionResetError("client went away mid-spawn")

    monkeypatch.setattr(r.daemon, "spawn_session", dies_after_claim)
    lost = r.start(body())
    assert lost.status_code == 409
    assert lost.json()["code"] == "create_indeterminate"
    held = lost.json()["session_id"]
    assert re.fullmatch(r"[0-9a-f]{12}", held)
    pending = r.rows()
    assert len(pending) == 1 and pending[0][3] is None, "the claim survives, unfinished"

    # Same key, now with the owner verifiable: the SID is recovered, not reminted.
    monkeypatch.setattr(r.daemon, "spawn_session", original)

    async def finds_owner(session_id):
        assert session_id == held
        return 970123

    monkeypatch.setattr(r.daemon, "recover_started_session", finds_owner)
    retried = r.start(body())
    assert retried.status_code == 200
    assert retried.json() == {"ok": True, "pid": 970123, "session_id": held}
    assert len(r.rows()) == 1


def test_completed_replay_reconciles_current_owner_not_the_recorded_pid(tmp_path, monkeypatch):
    """A pid in a finished receipt is history; PID reuse would address another session."""
    r = rig(tmp_path, monkeypatch)
    assert r.start(body()).status_code == 200
    (row,) = r.rows()
    recorded = completed(row)
    assert recorded["pid"] == 970123

    async def current_owner(session_id):
        assert session_id == recorded["session_id"]
        return 975555  # restarted runtime, same durable identity

    monkeypatch.setattr(r.daemon, "recover_started_session", current_owner)
    replay = r.start(body())
    assert replay.status_code == 200
    assert replay.json() == {"ok": True, "pid": 975555, "session_id": recorded["session_id"]}
    assert r.calls == 1  # no fresh spawn


def test_completed_replay_without_a_live_owner_holds_the_sid(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    assert r.start(body()).status_code == 200
    (row,) = r.rows()
    recorded = completed(row)

    async def no_owner(_session_id):
        return None

    monkeypatch.setattr(r.daemon, "recover_started_session", no_owner)
    replay = r.start(body())
    assert replay.status_code == 409
    assert replay.json() == {
        "error": "create_indeterminate",
        "code": "create_indeterminate",
        "session_id": recorded["session_id"],
    }
    assert "pid" not in replay.json()
    assert r.calls == 1


def test_pending_claim_adopts_only_a_verified_exact_owner(tmp_path, monkeypatch):
    """Restart with an unfinished claim: adopt, complete, and never re-spawn."""
    r = rig(tmp_path, monkeypatch)
    (r.root).mkdir(parents=True, exist_ok=True)
    receipts = StartReceipts(r.root)
    _, encoded = canonical_request(body())
    fresh, chosen, sid, answer = receipts._claim(
        KEY,
        encoded,
        lambda: {"cwd": "/synthetic", "provider": "openai", "model_id": "fixture-model"},
    )
    assert fresh and answer is None
    r.daemon._start_receipts = receipts

    record = type("Record", (), {"pid": 972222})()
    seen: dict[str, str] = {}

    def find(_root, session_id):
        seen["sid"] = session_id
        return record, None

    async def prepared(_record):
        return None

    monkeypatch.setattr(attach_client, "find_runtime_record", find)
    monkeypatch.setattr(r.daemon, "_prepare_phone_record", prepared)
    adopted = r.start(body())
    assert adopted.status_code == 200
    assert adopted.json() == {"ok": True, "pid": 972222, "session_id": sid}
    assert seen["sid"] == sid
    assert r.calls == 0
    assert completed(r.rows()[0])["session_id"] == sid


def test_pending_claim_with_no_owner_stays_unresolved_without_spawning(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    receipts = StartReceipts(r.root)
    _, encoded = canonical_request(body())
    _, _, sid, _ = receipts._claim(
        KEY,
        encoded,
        lambda: {"cwd": "/synthetic", "provider": "openai", "model_id": "fixture-model"},
    )
    r.daemon._start_receipts = receipts

    held = r.start(body())
    assert held.status_code == 409
    assert held.json()["session_id"] == sid
    assert r.calls == 0
    # Still queryable afterwards: the same key answers the same held identity.
    assert r.start(body()).json()["session_id"] == sid


def test_cancelled_request_leaves_a_queryable_receipt(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    gate = asyncio.Event()
    released: list[str] = []

    async def slow(cwd, provider=None, model_id=None, resume=None, effort=None):
        # The receipt path always resumes under the SID it claimed; a missing
        # one would be the defect this cell exists to catch.
        assert resume is not None
        released.append(resume)
        await gate.wait()
        return 970123

    monkeypatch.setattr(r.daemon, "spawn_session", slow)
    receipts = StartReceipts(r.root)
    r.daemon._start_receipts = receipts

    async def scenario():
        pending = asyncio.create_task(
            receipts.start(
                body(),
                lambda: {"cwd": "/synthetic", "provider": "openai", "model_id": "fixture-model"},
                spawn_adapter(r.daemon),
                r.daemon.recover_started_session,
            )
        )
        while not r.rows():
            await asyncio.sleep(0.01)
        pending.cancel()
        gate.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        # The shielded operation finishes and records its identity.
        for _ in range(200):
            if r.rows() and r.rows()[0][3] is not None:
                break
            await asyncio.sleep(0.01)
        return r.rows()[0][2]

    sid = asyncio.run(scenario())
    assert released == [sid]
    assert completed(r.rows()[0])["session_id"] == sid

    async def owner(_session_id):
        return 970123

    monkeypatch.setattr(r.daemon, "recover_started_session", owner)
    retried = r.start(body())
    assert retried.json()["session_id"] == sid


# --------------------------------------------------------------------------
# Refusals happen before side effects
# --------------------------------------------------------------------------


def test_mismatched_body_under_the_same_key_is_refused(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    assert r.start(body()).status_code == 200
    conflict = r.start(body(model_id="another-model"))
    assert conflict.status_code == 409
    assert conflict.json()["code"] == "create_conflict"
    assert r.calls == 1


def test_invalid_key_and_unknown_fields_are_refused(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    invalid = r.start(body(create_request_id="not-a-uuid"))
    assert invalid.json()["code"] == "invalid_create_request_id"
    assert r.start(body(account="someone-else")).json()["code"] == "invalid_start_request"
    assert r.calls == 0
    assert not r.receipts_path.exists()


def test_authentication_and_origin_precede_claim_and_replay(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    anonymous = TestClient(build_app(r.daemon), follow_redirects=False)
    denied = anonymous.post("/api/sessions/start", json=body())
    assert denied.status_code in (401, 403)
    cross = r.client.post(
        "/api/sessions/start", json=body(), headers={"Origin": "http://evil.example"}
    )
    assert cross.status_code in (401, 403)
    assert r.calls == 0
    assert not r.receipts_path.exists()


# --------------------------------------------------------------------------
# Body byte cap: refused before buffering or parsing, with no side effect
# --------------------------------------------------------------------------

TOO_LARGE = {"error": "start_request_too_large", "code": "start_request_too_large"}


def at_size(payload: dict[str, object], size: int) -> bytes:
    """``payload`` as JSON padded to exactly ``size`` bytes.

    The padding is insignificant whitespace, so the parsed body is unchanged and
    a body AT the cap can be a genuinely admissible start, not merely "not 413".
    """
    raw = json.dumps(payload, separators=(",", ":")).encode()
    assert len(raw) < size
    return raw[:-1] + b" " * (size - len(raw)) + b"}"


def stream_post(r: Rig, raw: bytes, chunk: int = 64 * 1024) -> tuple[httpx.Response, int]:
    """POST ``raw`` chunked with NO Content-Length, through a real ASGI stream.

    ``TestClient`` hands the app the whole body in one message, which cannot show
    whether the route stops reading early. ``httpx.ASGITransport`` delivers each
    chunk as its own ``http.request`` message, and the generator counts what the
    route actually pulled before answering.
    """
    pulled = 0

    async def chunks():
        nonlocal pulled
        for start in range(0, len(raw), chunk):
            piece = raw[start : start + chunk]
            pulled += len(piece)
            yield piece

    async def scenario() -> httpx.Response:
        transport = httpx.ASGITransport(app=build_app(r.daemon))
        # The authenticated session cookie, copied by value: the sync client's
        # jar is not an async client's jar.
        cookies = {name: value for name, value in r.client.cookies.items()}
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver", cookies=cookies
        ) as client:
            return await client.post(
                "/api/sessions/start",
                content=chunks(),
                headers={"content-type": "application/json"},
            )

    response = asyncio.run(scenario())
    return response, pulled


def assert_no_side_effect(r: Rig) -> None:
    assert r.calls == 0
    assert not r.receipts_path.exists()


def test_oversized_declared_body_is_refused_before_parsing(tmp_path, monkeypatch):
    """The reviewer's reproduction: an ~8 MiB keyed body with an honest length."""
    r = rig(tmp_path, monkeypatch)
    raw = json.dumps(body(cwd="x" * (8 * 1024 * 1024))).encode()
    refused = r.client.post(
        "/api/sessions/start", content=raw, headers={"content-type": "application/json"}
    )
    assert refused.status_code == 413
    assert refused.json() == TOO_LARGE
    assert_no_side_effect(r)


def test_lying_content_length_is_bounded_by_the_bytes_read(tmp_path, monkeypatch):
    """The header is the client's claim, never the bound."""
    r = rig(tmp_path, monkeypatch)
    raw = at_size(body(), START_BODY_MAX_BYTES + 1)
    refused = r.client.post(
        "/api/sessions/start",
        content=raw,
        headers={"content-type": "application/json", "content-length": "64"},
    )
    assert refused.status_code == 413
    assert refused.json() == TOO_LARGE
    assert_no_side_effect(r)


def test_chunked_body_without_a_length_stops_reading_at_the_cap(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    raw = at_size(body(), 8 * 1024 * 1024)
    refused, pulled = stream_post(r, raw)
    assert "content-length" not in refused.request.headers
    assert refused.status_code == 413
    assert refused.json() == TOO_LARGE
    # Stopped within one chunk of the cap rather than buffering all 8 MiB.
    assert pulled <= START_BODY_MAX_BYTES + 64 * 1024 < len(raw)
    assert_no_side_effect(r)


def test_unkeyed_oversized_body_is_refused_too(tmp_path, monkeypatch):
    """The route cannot know a body is keyed until it parses it."""
    r = rig(tmp_path, monkeypatch)
    raw = at_size({"cwd": "~"}, START_BODY_MAX_BYTES + 1)
    refused, _ = stream_post(r, raw)
    assert refused.status_code == 413
    assert refused.json() == TOO_LARGE
    assert_no_side_effect(r)


@pytest.mark.parametrize("framing", ["content-length", "chunked"])
def test_byte_cap_boundary_admits_at_and_refuses_one_over(tmp_path, monkeypatch, framing):
    r = rig(tmp_path, monkeypatch)

    def send(raw: bytes) -> httpx.Response:
        if framing == "chunked":
            return stream_post(r, raw, chunk=4096)[0]
        return r.client.post(
            "/api/sessions/start", content=raw, headers={"content-type": "application/json"}
        )

    over = send(at_size(body(), START_BODY_MAX_BYTES + 1))
    assert over.status_code == 413
    assert over.json() == TOO_LARGE
    assert_no_side_effect(r)

    at_cap = send(at_size(body(), START_BODY_MAX_BYTES))
    assert at_cap.status_code == 200
    assert r.calls == 1
    assert [row[2] for row in r.rows()] == [at_cap.json()["session_id"]]


def test_cap_never_refuses_the_largest_schema_valid_body(tmp_path, monkeypatch):
    """Worst-case encoding of three maximal fields still reaches field validation.

    An astral character is one code point but 12 JSON bytes when escaped, so
    this is the most bytes a body inside the per-field bounds can take.
    """
    r = rig(tmp_path, monkeypatch)
    widest = "\U0001f600" * MAX_FIELD_CHARS
    payload = body(cwd=widest, provider=widest, model_id=widest)
    raw = json.dumps(payload, ensure_ascii=True, indent=1).encode()
    assert len(raw) <= START_BODY_MAX_BYTES
    reply = r.client.post(
        "/api/sessions/start", content=raw, headers={"content-type": "application/json"}
    )
    assert reply.status_code != 413
    assert reply.json()["code"] != "start_request_too_large"


def test_capacity_refuses_new_keys_before_side_effects_and_still_replays_known(
    tmp_path, monkeypatch
):
    r = rig(tmp_path, monkeypatch, capacity=1)
    assert r.start(body()).status_code == 200
    other = body(create_request_id="9a8b7c6d-1111-4222-8333-444455556666")
    refused = r.start(other)
    assert refused.status_code == 503
    assert refused.json()["code"] == "create_capacity"
    assert r.calls == 1
    assert len(r.rows()) == 1
    assert r.start(body()).json()["session_id"] == r.rows()[0][2]


def test_corrupt_store_fails_closed(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    r.root.mkdir(parents=True, exist_ok=True)
    r.receipts_path.write_bytes(b"this is not a sqlite database")
    broken = r.start(body())
    assert broken.status_code == 503
    assert broken.json()["code"] == "create_receipts_unavailable"
    assert r.calls == 0


def test_unwritable_store_path_fails_closed(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    r.receipts_path.mkdir(parents=True)  # a directory where the store file belongs
    broken = r.start(body())
    assert broken.status_code == 503
    assert broken.json()["code"] == "create_receipts_unavailable"
    assert r.calls == 0


# --------------------------------------------------------------------------
# Frozen intent and legacy compatibility
# --------------------------------------------------------------------------


def test_omitted_defaults_are_resolved_once_and_frozen(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    omitted = body(model_id=None)
    first = r.start(omitted)
    assert first.status_code == 200
    resolved = json.loads(r.rows()[0][1])
    assert resolved["model_id"] and resolved["provider"] == "openai"

    # A later default change cannot rewrite what the first admission chose.
    import local_operator.model.defaults as defaults

    monkeypatch.setattr(defaults, "default_model_for", lambda _provider: "changed-default")
    replay = r.start(omitted)
    assert replay.json()["session_id"] == first.json()["session_id"]
    assert json.loads(r.rows()[0][1])["model_id"] == resolved["model_id"]
    assert r.calls == 1


def test_legacy_callers_keep_the_shipped_response_and_never_touch_the_store(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    legacy = r.start({"cwd": "~", "provider": "openai", "model_id": "fixture-model"})
    assert legacy.status_code == 200
    payload = legacy.json()
    assert set(payload) == {"ok", "pid", "session_id"}
    assert payload["ok"] is True and payload["pid"] == 970123
    assert re.fullmatch(r"[0-9a-f]{12}", payload["session_id"])
    assert r.calls == 1
    assert not r.receipts_path.exists()


def test_warm_is_gated_empty_and_never_a_creation(tmp_path, monkeypatch):
    from local_operator.session.runtime import standby

    r = rig(tmp_path, monkeypatch)
    hints = []
    monkeypatch.setattr(r.daemon._standby, "hint", lambda: hints.append(True))
    url = "/api/sessions/warm"
    assert r.client.post(url, json={}).status_code == 200  # disabled in the suite
    monkeypatch.setattr(standby, "disabled", lambda: False)
    anonymous = TestClient(build_app(r.daemon))
    assert anonymous.post(url, json={}).status_code == 401
    assert r.client.post(url, json={}, headers={"Origin": "http://evil.example"}).status_code == 403
    for raw in (b"", b"[]", b"null", b"{", b'{"session_id":"fixture"}', b'{"draft":"x"}'):
        assert r.client.post(url, content=raw).status_code == 400
    assert r.client.post(url, content=iter([b"{", b" " * 100, b"}"])).status_code == 413
    assert not hints
    assert r.client.get("/api/sessions").json()["capabilities"]["session_start"]["prewarm"]
    assert r.client.post(url, json={}).json() == {"ok": True}
    r.daemon.dial_registrants = False
    assert "prewarm" not in r.client.get("/api/sessions").json()["capabilities"]["session_start"]
    assert r.client.post(url, json={}).status_code == 200
    assert hints == [True]
    assert not r.calls and not r.receipts_path.exists() and not r.daemon.table.entries


def test_capability_is_advertised_only_on_an_authenticated_listing(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    payload = r.client.get("/api/sessions").json()
    assert payload["capabilities"]["session_start"] == {
        "version": 1,
        "durable_idempotency": True,
        "accept_starting": True,
        "receipt_capacity": 4096,
        "effort": True,
        "agent": True,
        "team": True,
    }
    anonymous = TestClient(build_app(r.daemon), follow_redirects=False)
    assert anonymous.get("/api/sessions").status_code in (401, 403)


@pytest.mark.asyncio
@pytest.mark.parametrize("photo", [False, True])
async def test_starting_queues_a_real_first_turn_before_ready(tmp_path, monkeypatch, photo):
    """Hold the handshake, then reopen the spool with a real runtime and replay."""
    # The upload helpers use httpx, not Starlette's httpx2 client.
    from httpx import ASGITransport, AsyncClient

    from local_operator.agents import AgentRegistry
    from local_operator.harness.types import Message
    from local_operator.mobile.daemon import PROMPT_WAKE_DEADLINE_S
    from local_operator.session.model_selection import read_model_selection
    from local_operator.session.runtime import inbox, process
    from local_operator.session.runtime.serving import ServingSessionHandle
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript
    from local_operator.teams import TeamRegistry
    from local_operator.wakes import spooled
    from tests.e2e.harness import TEST_MODEL, ScriptedStream, text_turn
    from tests.unit.mobile.test_image_uploads import COMMAND, _chunk, _photo, _send
    from tests.unit.session.runtime.test_prompt_admission_race import _idle

    r = rig(tmp_path, monkeypatch)
    _seed_targets(r.root)
    # Never touch the host's OS wake supervisor. The durable obligation and
    # the actual owner's boot drain, not the OS launcher, are under test.
    monkeypatch.setattr(spooled, "_raise_reader", lambda *_: None)
    ready = asyncio.Event()
    starts = []

    async def blocked(cwd, provider, model, sid, effort, *, on_spawned, ready_timeout_s):
        assert ready_timeout_s == PROMPT_WAKE_DEADLINE_S
        assert _attachment(r.root, sid) == {"team": "squad", "agent": "", "goal": ""}
        selection = read_model_selection(r.root / "sessions" / sid)
        assert selection is not None
        assert selection.selector == f"{provider}/{model}"
        assert selection.effort == effort == "high"
        starts.append(sid)
        on_spawned(970123)
        await ready.wait()
        return 970123

    daemon = MobileDaemon(port=0, password="fixture-password")
    monkeypatch.setattr(daemon, "_spawn_session", blocked)
    transport = ASGITransport(app=build_app(daemon))
    target = "/api/sessions/start"
    payload = body(team="SQUAD", model_id="gpt-4o", effort="high", accept_starting=True)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        assert (await client.post(target, json=payload)).status_code in (401, 403)
        await client.post("/login", data={"password": "fixture-password"})
        bad = await client.post(target, json={**payload, "accept_starting": 1})
        assert bad.status_code == 400 and not r.rows()
        response = await asyncio.wait_for(client.post(target, json=payload), 10)
        assert response.status_code == 200, response.text
        sid = response.json()["session_id"]
        assert response.json() == {"ok": True, "starting": True, "session_id": sid}
        assert (await client.post(target, json=payload)).json() == response.json()
        conflict = await client.post(target, json={**payload, "team": "elsewhere"})
        assert conflict.status_code == 409 and conflict.json()["code"] == "create_conflict"
        legacy = asyncio.create_task(
            client.post(target, json={**payload, "accept_starting": False})
        )
        directory = r.root / "sessions" / sid
        assert r.rows()[0][2:] == (sid, None)
        command = {"op": "prompt", "text": "early hello", "command_id": COMMAND}
        url = f"/api/sessions/{sid}/command"
        unknown = await client.post("/api/sessions/no-such-chat/command", json=command)
        assert unknown.status_code == 409
        assert not (r.root / "sessions" / "no-such-chat").exists()
        assert (await client.post(url, json={**command, "command_id": "bad"})).status_code == 422
        for malformed in ({"digest": "f" * 32}, {"data_b64": 123}, {"data_b64": "invalid"}):
            rejected = await client.post(url, json={**command, "images": [malformed]})
            assert rejected.status_code == 422, rejected.text
        with monkeypatch.context() as patch:
            patch.setattr(inbox, "append_for_successor", lambda *a, **kw: False)
            assert (await client.post(url, json=command)).status_code == 502
        assert not inbox.peek_inbox(directory)
        raw = _photo() if photo else b""
        if photo:
            assert (await _chunk(client, raw, session=sid)).status_code == 200
            assert (await _send(client, [raw], session="no-such-chat")).status_code == 409

        for _ in range(2):  # same command after a lost HTTP response
            ack = (
                await _send(client, [raw], session=sid)
                if photo
                else await client.post(url, json=command)
            )
            assert ack.json() == {"ok": True, "detail": "queued"}, ack.text
        rows = inbox.peek_inbox(directory)
        assert [row.command_id for row in rows] == [COMMAND]
        assert rows[0].sender == {"remote_origin": True, "input_surface": "mobile"}
        assert bool(rows[0].image_refs) == photo
        turn = spooled.read_spooled_turn(r.root, sid)
        assert turn is not None
        assert turn["cwd"] == str(tmp_path.resolve())
        assert not legacy.done() and starts == [sid]
        ready.set()
        assert (await legacy).json() == {"ok": True, "pid": 970123, "session_id": sid}
        assert not daemon.start_receipts().starting

    # No relay or HTTP client participates in delivery or deduplication.
    stream = ScriptedStream([text_turn("done"), text_turn("unexpected duplicate")])
    session = Session(
        model=TEST_MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(directory),
        system_blocks_provider=lambda *_: [],
        cwd=str(tmp_path),
        agent_registry=AgentRegistry(r.root),
        team_registry=TeamRegistry(r.root),
    )
    assert session.active_team_name == "squad"
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    try:
        await asyncio.wait_for(process._drain_inbox_into(handle), 10)
        await asyncio.wait_for(_idle(session, handle), 10)
        assert handle.has_admitted_command(COMMAND)
        assert not inbox.peek_inbox(directory)
        assert spooled.read_spooled_turn(r.root, sid) is None
        before = len(stream.requests)
        assert before > 0
        await handle.prompt("retry", command_id=COMMAND)
        await asyncio.wait_for(_idle(session, handle), 10)
        assert len(stream.requests) == before
        users = [
            message
            for message in session.history()
            if isinstance(message, Message) and message.role == "user"
        ]
        assert len(users) == 1
        if photo:
            assert any(
                getattr(block, "digest", None) == rows[0].image_refs[0]["digest"]
                for block in users[0].content
            )
    finally:
        await handle.dispose()


def test_protocol_doc_matches_the_advertised_contract():
    """The doc is the contract native codes against; keep the two in step."""
    doc_path = Path(__file__).resolve().parents[3] / "docs" / "design" / "mobile-start-receipts.md"
    doc = doc_path.read_text()
    for token in (
        "create_request_id",
        "session_start",
        "create_conflict",
        "create_indeterminate",
        "create_capacity",
        "create_receipts_unavailable",
        "start_request_too_large",
        "invalid_start_effort",
        "invalid_start_target",
        "unknown_start_target",
        "start_target_registry_unavailable",
        "start_target_unsaved",
        "/api/start-targets",
    ):
        assert token in doc
    # The documented byte cap is the enforced one.
    assert f"{START_BODY_MAX_BYTES:,} bytes" in doc


# --------------------------------------------------------------------------
# Birth effort (operator build-453 feedback: "make sure that both model and
# effort are selectable")
# --------------------------------------------------------------------------


@pytest.mark.parametrize("keyed", [True, False])
def test_chosen_effort_reaches_the_spawn_normalised(tmp_path, monkeypatch, keyed):
    r = rig(tmp_path, monkeypatch)
    # Annotated: the literal infers as dict[str, str], and dict invariance
    # would reject the union against start()'s dict[str, object] parameter.
    payload: dict[str, object] = (
        body(effort=" Medium ") if keyed else {"cwd": "~", "effort": "Medium"}
    )
    response = r.start(payload)
    assert response.status_code == 200, response.text
    assert r.efforts == ["medium"]
    if keyed:
        # Stored in both the fingerprinted intent and the frozen resolution, so
        # a replay re-spawns (or reconciles) at the level first admitted.
        assert json.loads(r.rows()[0][1])["effort"] == "medium"


@pytest.mark.parametrize("keyed", [True, False])
@pytest.mark.parametrize("effort", ["turbo", 3, ["high"]])
def test_unknown_effort_is_refused_before_any_side_effect(tmp_path, monkeypatch, keyed, effort):
    r = rig(tmp_path, monkeypatch)
    payload = body(effort=effort) if keyed else {"cwd": "~", "effort": effort}
    response = r.start(payload)
    assert response.status_code == 400
    assert response.json()["code"] == "invalid_start_effort"
    assert r.calls == 0
    assert r.rows() == []


@pytest.mark.parametrize("keyed", [True, False])
def test_the_router_auto_sentinel_is_a_startable_effort(tmp_path, monkeypatch, keyed):
    """Operator report 2026-12-09: a phone start on Radient ``auto`` at Auto
    effort was refused ``invalid_start_effort`` before any session existed.
    ``/api/models`` publishes the router ladder with ``auto`` leading, so the
    phone offers it; the start must admit it and carry it to the child, whose
    clamp keeps it on the router (the server resolves it) and maps it to the
    model's default anywhere else."""
    r = rig(tmp_path, monkeypatch)
    payload: dict[str, object] = body(effort=" Auto ") if keyed else {"cwd": "~", "effort": "AUTO"}
    response = r.start(payload)
    assert response.status_code == 200, response.text
    assert r.efforts == ["auto"]
    if keyed:
        assert json.loads(r.rows()[0][1])["effort"] == "auto"


def test_every_router_ladder_rung_is_startable():
    """The start vocabulary must cover every rung a router ladder publishes, or
    the phone offers a level its own start route refuses (the defect above)."""
    from local_operator.mobile.start_receipts import start_effort
    from local_operator.model.configure import (
        ROUTER_EFFORT_FALLBACK,
        ROUTER_EFFORT_LADDERS,
    )

    for ladder in (*ROUTER_EFFORT_LADDERS.values(), ROUTER_EFFORT_FALLBACK):
        for rung in ladder:
            assert start_effort(rung) == rung


def test_the_child_clamp_keeps_auto_on_the_router_and_defaults_elsewhere():
    """Documentation, not a regression guard: what the admitted word means once
    it reaches the clamp (``resolve_effort_in`` is unchanged by this fix)."""
    from local_operator.model.effort import resolve_effort_in

    assert resolve_effort_in(("auto", "low", "medium", "high"), "auto", "auto") == "auto"
    assert resolve_effort_in(("low", "medium", "high"), "high", "auto") == "high"
    assert resolve_effort_in((), None, "auto") is None


@pytest.mark.parametrize("keyed", [True, False])
@pytest.mark.parametrize("omitted", [{}, {"effort": None}, {"effort": "  "}])
def test_omitted_effort_spawns_on_the_configured_default(tmp_path, monkeypatch, keyed, omitted):
    r = rig(tmp_path, monkeypatch)
    payload = {**body(), **omitted} if keyed else {"cwd": "~", **omitted}
    assert r.start(payload).status_code == 200
    # ``None`` is the spawn's "no birth level": the child reads ``model_effort``
    # itself, exactly as before the field existed.
    assert r.efforts == [None]
    if keyed:
        assert "effort" not in json.loads(r.rows()[0][1])


def test_an_effortless_request_fingerprints_exactly_as_before_the_field():
    """Receipts already on disk were fingerprinted without ``effort``; their
    retries must keep matching, or every one answers ``create_conflict``."""
    _, request = canonical_request(body())
    assert request == ('{"cwd":"~","model_id":"fixture-model","provider":"openai"}')
    _, chosen = canonical_request(body(effort="high"))
    assert json.loads(chosen)["effort"] == "high"


def test_the_same_key_with_a_different_effort_is_a_conflict(tmp_path, monkeypatch):
    r = rig(tmp_path, monkeypatch)
    assert r.start(body(effort="low")).status_code == 200
    conflict = r.start(body(effort="high"))
    assert conflict.status_code == 409
    assert conflict.json()["code"] == "create_conflict"
    assert r.calls == 1


def test_effort_reaches_the_child_environment_and_absence_scrubs_it(tmp_path, monkeypatch):
    """The real ``_spawn_session`` env, up to the process boundary: a chosen
    level rides ``LOP_MOBILE_CHILD_EFFORT`` (the channel ``process.amain``
    reads), and an omitted one must not inherit a parent session's level."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("LOP_MOBILE_CHILD_EFFORT", "max")  # inherited from a parent
    daemon = MobileDaemon(port=0, password="fixture-password")
    envs: list[dict[str, str]] = []

    class Spawned(Exception):
        pass

    def capture(*_args, env, **_kwargs):
        envs.append(dict(env))
        raise Spawned

    import local_operator.mobile.daemon as daemon_module

    monkeypatch.setattr(daemon_module, "spawn_disclaimed", capture)
    for effort in ("medium", None):
        with pytest.raises(Spawned):
            asyncio.run(daemon._spawn_session(str(tmp_path), None, None, SID, effort))
    assert envs[0]["LOP_MOBILE_CHILD_EFFORT"] == "medium"
    assert "LOP_MOBILE_CHILD_EFFORT" not in envs[1]
    # A level alone is a birth sample, not a model override.
    assert "LOP_MODEL_SELECTION_OVERRIDE" not in envs[0]


# --------------------------------------------------------------------------
# Launch target (operator: "make this available to be able to start a
# conversation with a team enabled" from the phone's new chat)
# --------------------------------------------------------------------------


def _seed_targets(root: Path, *, broken_member: bool = False) -> None:
    """One custom role and one team in the rig's isolated config root.

    ``manager``/``coder`` resolve as packaged seeds, so the team needs no
    install of its own roster; ``broken_member`` adds a slot naming nothing.
    """
    from datetime import datetime, timezone

    from local_operator.agents import AgentEditFields, AgentRegistry
    from local_operator.teams import Team, TeamMember, TeamRegistry

    root.mkdir(parents=True, exist_ok=True)
    fields: dict[str, object] = {
        key: None for key in AgentEditFields.model_fields if key not in ("name", "tags")
    }
    AgentRegistry(root).create_agent(
        AgentEditFields(**{**fields, "name": "auditor", "description": "Audits", "tags": ["role"]})
    )
    members = [TeamMember(role="coder")]
    if broken_member:
        members.append(TeamMember(role="ghost-role"))
    TeamRegistry(root).save_team(
        Team(
            id="t-squad",
            name="squad",
            created_date=datetime.now(timezone.utc),
            description="Fixture team",
            manager="manager",
            members=members,
        )
    )


def _attachment(root: Path, sid: str) -> dict[str, str] | None:
    path = root / "sessions" / sid / "attachment.json"
    return json.loads(path.read_text()) if path.is_file() else None


class TargetRig(Rig):
    """A rig whose spawn spy records the sidecar AS THE CHILD WOULD SEE IT."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **seed: bool):
        super().__init__(tmp_path, monkeypatch)
        _seed_targets(self.root, **seed)
        self.seen: list[dict[str, str] | None] = []
        inner = self.daemon.spawn_session

        async def spawn(cwd, provider=None, model_id=None, resume=None, effort=None):
            self.seen.append(_attachment(self.root, str(resume)))
            return await inner(cwd, provider, model_id, resume, effort)

        monkeypatch.setattr(self.daemon, "spawn_session", spawn)

    def session_dirs(self) -> list[str]:
        sessions = self.root / "sessions"
        return sorted(p.name for p in sessions.iterdir()) if sessions.is_dir() else []


def _target_body(keyed: bool, **fields: object) -> dict[str, object]:
    return body(**fields) if keyed else {"cwd": "~", **fields}


@pytest.mark.parametrize("keyed", [True, False])
@pytest.mark.parametrize(
    "fields,expected",
    [
        ({"team": "SQUAD"}, {"team": "squad", "agent": ""}),
        ({"agent": " auditor "}, {"team": "", "agent": "auditor"}),
        ({"agent": "coder", "team": "  "}, {"team": "", "agent": "coder"}),
    ],
)
def test_target_is_bound_canonically_before_the_child_spawns(
    tmp_path, monkeypatch, keyed, fields, expected
):
    r = TargetRig(tmp_path, monkeypatch)
    response = r.start(_target_body(keyed, **fields))
    assert response.status_code == 200, response.text
    sid = response.json()["session_id"]
    # The spy read the sidecar at spawn time: it was ALREADY there, which is
    # what lets ``Session.__init__``'s restore bind before the first turn.
    assert r.seen == [{**expected, "goal": ""}]
    assert _attachment(r.root, sid) == {**expected, "goal": ""}
    if keyed:
        kind = next(k for k in ("agent", "team") if expected[k])
        intent_name = str(fields[kind]).strip()
        assert json.loads(r.rows()[0][1])[kind] == expected[kind]
        # The fingerprinted intent keeps the caller's spelling.
        assert json.loads(canonical_request(_target_body(True, **fields))[1])[kind] == intent_name


@pytest.mark.parametrize("keyed", [True, False])
@pytest.mark.parametrize(
    "fields",
    [
        {"agent": "auditor", "team": "squad"},
        {"team": 7},
        {"agent": ["coder"]},
        {"team": "x" * 129},
    ],
)
def test_malformed_or_double_target_is_refused_before_any_side_effect(
    tmp_path, monkeypatch, keyed, fields
):
    r = TargetRig(tmp_path, monkeypatch)
    response = r.start(_target_body(keyed, **fields))
    assert response.status_code == 400
    assert response.json()["code"] == "invalid_start_target"
    assert r.calls == 0
    assert r.rows() == []
    assert r.session_dirs() == []


@pytest.mark.parametrize("keyed", [True, False])
@pytest.mark.parametrize(
    "fields,broken,unresolved",
    [
        ({"team": "nope"}, False, {"team": None, "slot": "team", "member": "nope"}),
        ({"agent": "nope"}, False, {"team": None, "slot": "agent", "member": "nope"}),
        ({"team": "squad"}, True, {"team": "squad", "slot": "member", "member": "ghost-role"}),
    ],
)
def test_unknown_target_is_a_404_not_a_broken_receipt_store(
    tmp_path, monkeypatch, keyed, fields, broken, unresolved
):
    """Regression guard for the ``_database`` trap: ``UnresolvedTarget`` is a
    ``KeyError`` and would otherwise surface as ``create_receipts_unavailable``."""
    r = TargetRig(tmp_path, monkeypatch, broken_member=broken)
    response = r.start(_target_body(keyed, **fields))
    assert response.status_code == 404, response.text
    assert response.json()["code"] == "unknown_start_target"
    assert response.json()["unresolved"] == unresolved
    assert r.calls == 0
    assert r.rows() == []
    assert r.session_dirs() == []


@pytest.mark.parametrize("keyed", [True, False])
def test_registry_failure_is_a_typed_503_with_nothing_written(tmp_path, monkeypatch, keyed):
    from local_operator.server.utils import desktop_profiles
    from local_operator.session.errors import ProfileRegistryUnavailable

    r = TargetRig(tmp_path, monkeypatch)

    def unavailable(*_args, **_kwargs):
        raise ProfileRegistryUnavailable(1)

    monkeypatch.setattr(desktop_profiles, "validate_target", unavailable)
    response = r.start(_target_body(keyed, team="squad"))
    assert response.status_code == 503, response.text
    assert response.json()["code"] == "start_target_registry_unavailable"
    assert r.calls == 0
    assert r.rows() == []
    assert r.session_dirs() == []


@pytest.mark.parametrize("keyed", [True, False])
def test_unsaved_binding_refuses_and_never_spawns(tmp_path, monkeypatch, keyed):
    from local_operator import resume as resume_module

    r = TargetRig(tmp_path, monkeypatch)
    # The best-effort writer's observable failure mode: nothing lands.
    monkeypatch.setattr(resume_module, "write_session_attachment", lambda *a, **k: None)
    response = r.start(_target_body(keyed, team="squad"))
    assert response.status_code == 503, response.text
    assert response.json()["code"] == "start_target_unsaved"
    assert r.calls == 0
    if keyed:
        # The claim already minted the SID; its retry answers that SID, as a
        # failed temporary mark's does.
        sid = response.json()["session_id"]
        assert [row[2] for row in r.rows()] == [sid]


def test_a_targetless_request_fingerprints_exactly_as_before_the_field():
    _, request = canonical_request(body())
    assert request == '{"cwd":"~","model_id":"fixture-model","provider":"openai"}'
    _, blank = canonical_request(body(agent=None, team="  "))
    assert blank == request


def test_the_same_key_with_a_different_target_is_a_conflict_and_replay_keeps_the_sidecar(
    tmp_path, monkeypatch
):
    r = TargetRig(tmp_path, monkeypatch)
    first = r.start(body(team="squad"))
    assert first.status_code == 200, first.text
    sid = first.json()["session_id"]
    # The user later cleared the team in that chat; a lost-response replay
    # must not re-bind it (the sidecar is written on the FRESH start only).
    (r.root / "sessions" / sid / "attachment.json").write_text(
        json.dumps({"team": "", "agent": "", "goal": ""})
    )
    monkeypatch.setattr(
        r.daemon,
        "recover_started_session",
        lambda sid_: asyncio.sleep(0, result={"ok": True, "pid": 970123, "session_id": sid_}),
    )
    replay = r.start(body(team="squad"))
    assert replay.json().get("session_id") == sid
    assert _attachment(r.root, sid) == {"team": "", "agent": "", "goal": ""}
    for other in (body(team="SQUAD"), body(agent="auditor"), body()):
        conflict = r.start(other)
        assert conflict.status_code == 409
        assert conflict.json()["code"] == "create_conflict"
    assert r.calls == 1


def test_start_targets_lists_agents_and_teams_with_painted_labels(tmp_path, monkeypatch):
    from local_operator.agent_avatar import AgentIdentity

    r = TargetRig(tmp_path, monkeypatch)
    import local_operator.agent_avatar as avatar_module

    real_index = avatar_module.agent_index

    def index(root):
        rows = dict(real_index(root))
        rows["auditor"] = AgentIdentity(agent_id=rows["auditor"].agent_id, avatar_sha256="ab" * 32)
        return rows

    monkeypatch.setattr(avatar_module, "agent_index", index)
    payload = r.client.get("/api/start-targets").json()
    assert payload["degraded"] is False
    agents = {row["name"]: row for row in payload["agents"]}
    auditor = agents["auditor"]
    assert set(auditor) == {
        "name",
        "label",
        "kind",
        "source",
        "description",
        "agent_id",
        "avatar_sha256",
    }
    assert auditor["kind"] == "role" and auditor["source"] == "custom"
    assert auditor["agent_id"] and auditor["avatar_sha256"] == "ab" * 32
    # A packaged seed nobody installed: listed, with no id to fetch a picture by.
    assert agents["coder"]["agent_id"] is None and agents["coder"]["source"] == "builtin"
    from local_operator.display_labels import display_form

    assert agents["coder"]["label"] == display_form("coder", "Coder")
    assert payload["teams"] == [
        {
            "name": "squad",
            "label": "squad",
            "description": "Fixture team",
            "manager": "manager",
            "member_count": 1,
        }
    ]


def test_start_targets_degrades_on_registry_failure_and_is_gated(tmp_path, monkeypatch):
    from local_operator.server.utils import desktop_profiles

    r = TargetRig(tmp_path, monkeypatch)

    def broken(_registry):
        raise OSError("fixture: unreadable")

    monkeypatch.setattr(desktop_profiles, "profile_catalogue", broken)
    reply = r.client.get("/api/start-targets")
    assert reply.status_code == 200
    assert reply.json() == {"agents": [], "teams": [], "degraded": True}
    anonymous = TestClient(build_app(r.daemon), follow_redirects=False)
    assert anonymous.get("/api/start-targets").status_code in (401, 403)


def test_cloud_runner_daemon_admits_exported_workspace_for_keyed_start(tmp_path, monkeypatch):
    """Window B: the cloud runner's daemon answered HTTP 400
    ``invalid_start_directory`` to the desktop's keyed start with cwd=/workspace
    — HOME is /workspace/home and TMPDIR /workspace/tmp there, so the home/tmp
    gate refused the runner's own workspace root. With the runner's
    LOP_CLOUD_SESSION_ID marker and the LOP_CLOUD_WORKSPACE it now exports, the
    same keyed body admits and spawns; dropping the marker is the old 400."""
    from local_operator.mobile import daemon as daemon_mod

    r = rig(tmp_path, monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    repo = workspace / "repo"
    repo.mkdir(parents=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    # The task's HOME is /workspace/home (not tmp_path) and its TMPDIR is a
    # sibling of the workspace: pin a fake tmp so no ancestor allows it trivially.
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(daemon_mod, "_tmp_dir", lambda: str(scratch.resolve()))
    monkeypatch.setenv("LOP_CLOUD_SESSION_ID", "cloud-session-abc")
    monkeypatch.setenv("LOP_CLOUD_WORKSPACE", str(workspace))

    accepted = r.start(body(cwd=str(repo), create_request_id=str(uuid.uuid4())))
    assert accepted.status_code == 200, accepted.text
    assert r.spawns and r.spawns[0][0] == str(repo.resolve())

    # Negative control: remove the cloud-runner marker — the same keyed body is
    # refused with the exact code the live window hit.
    monkeypatch.delenv("LOP_CLOUD_SESSION_ID")
    refused = r.start(body(cwd=str(repo), create_request_id=str(uuid.uuid4())))
    assert refused.status_code == 400, refused.text
    assert refused.json()["code"] == "invalid_start_directory"
