"""A new chat's FIRST prompt queues durably instead of awaiting the cold boot.

THE INCIDENT THESE TESTS PIN (2026-12-25 ~13:44-13:46 ET). The operator sent a
message with a screenshot in a brand-new desktop chat. ``POST
/v1/desktop/sessions/{id}/messages`` held the HTTP request across the cold
runtime boot (``admit_prompt`` -> ``_ensure_bound``); on a loaded host the boot
was slower than the client's 25 s deadline, so the renderer said it could not
confirm the send and the retry no longer carried the attachment. The failed
attempts left three empty zero-message conversations with no transcript.

A brand-new chat has no transcript and no turn in flight, so the first prompt
can be made durable BEFORE a runtime exists: the route writes the same
``inbox.jsonl`` row the busy-owner queue writes (``_queue_or_refuse``), starts
``bridge.warm()`` in the background and answers ``queued`` immediately. The
runtime's boot drain then delivers the row -- with the same staged image and
file store refs -- through the ordinary prompt admission.

These cells drive the REAL route, the REAL receipt journal, the REAL inbox row
and the REAL boot-drain delivery. The bind is parked on an Event, so a route
that awaited the cold boot could not answer at all.
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import json
import struct
import time
import uuid
import zlib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.harness.types import DocumentContent, ImageContent, Message
from local_operator.mobile import attach_client
from local_operator.server.routes import desktop_sessions
from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.session.attachments import AttachmentStore
from local_operator.session.runtime import inbox as inbox_module
from local_operator.session.runtime import process as child_mod
from local_operator.session.runtime.inbox import (
    SOURCE_USER,
    SPOOL_RECEIPT_PROMPT,
    peek_inbox,
)
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.transcript import Transcript
from local_operator.wakes import spooled as spooled_module
from local_operator.wakes.spooled import read_spooled_turn
from tests.e2e.harness import ScriptedStream, build_session, text_turn
from tests.unit.session.runtime.test_prompt_admission_race import _idle

TOKEN = "synthetic-cold-first-prompt-token"
DEADLOCK_GUARD_S = 20.0
_PDF = b"%PDF-1.4\ncold first prompt attachment\n"


def _png() -> bytes:
    """A real 1x1 PNG: the owner-side image bound sniffs these bytes."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
        + chunk(b"IEND", b"")
    )


_PNG = _png()


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, str]]:
    """Synthetic token, isolated config dir and HOME; record the supervisor raise."""
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)
    raised: list[tuple[Path, str]] = []
    monkeypatch.setattr(
        spooled_module,
        "_raise_reader",
        lambda config_dir, session_id: raised.append((Path(config_dir), session_id)),
    )
    return raised


@pytest_asyncio.fixture(autouse=True)
async def _cleanup_held_warm_tasks() -> Any:
    """Never let a held-warm monitor leak into the next test or pool close."""
    yield
    tasks = list(desktop_sessions._COLD_QUEUE_WARM_TASKS)
    for t in tasks:
        t.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


class _ColdHarness:
    """One pool, one real router app, one synthetic empty session and its cwd."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.app = FastAPI()
        self.app.include_router(desktop_sessions.router)
        self.pool = DesktopSessions(root)
        self.app.state.desktop_sessions = self.pool
        self.app.state.config_manager = ConfigManager(config_dir=root)
        self.workspace = root / "workspace"
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.session_id = ""
        self.client: AsyncClient | None = None

    async def __aenter__(self) -> "_ColdHarness":
        self.session_id = await self.pool.create(str(self.workspace))
        self.client = AsyncClient(
            transport=ASGITransport(app=self.app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        return self

    async def __aexit__(self, *_: Any) -> None:
        if self.client is not None:
            await self.client.aclose()
        await self.pool.close()

    @property
    def directory(self) -> Path:
        return self.root / "sessions" / self.session_id

    async def post(self, body: dict[str, Any]) -> Any:
        assert self.client is not None
        return await self.client.post(f"/v1/desktop/sessions/{self.session_id}/messages", json=body)


class _ParkedBoot:
    """A cold bind parked on an Event until this test releases it.

    Patching ``_ensure_bound`` proves the route never awaited the boot: the
    handler returns while the fake bind is still suspended. ``calls`` records
    the ``foreground`` flag so the test can assert the warm used the background
    envelope (``False``).
    """

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[bool] = []

    async def bind_instance(self, *, foreground: bool = True) -> None:
        """For ``monkeypatch.setattr(bridge.remote, "_ensure_bound", ...)``."""
        self.calls.append(foreground)
        self.entered.set()
        await self.release.wait()

    async def bind_class(self, _self: Any, *, foreground: bool = True) -> None:
        """For a class-level patch (the bridge is created inside the request)."""
        self.calls.append(foreground)
        self.entered.set()
        await self.release.wait()


def _admit_recorder() -> tuple[list[dict[str, Any]], Any]:
    """A stand-in for the owner's admission: records the frame and admits it."""
    calls: list[dict[str, Any]] = []

    async def admit_prompt(text: str, **kwargs: Any) -> tuple[str, bool]:
        calls.append({"text": text, **kwargs})
        return "prompt admitted", False

    return calls, admit_prompt


async def _until(predicate: Any, *, why: str, timeout: float = 30.0) -> None:
    """Poll a REAL-clock bound until ``predicate`` holds (never a turn count)."""
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, why
        await asyncio.sleep(0.01)


def _fake_request(root: Path) -> Any:
    """The slice of Request ``_queue_cold_first_prompt`` reads (``store_root``)."""
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=root)))
    )


class _DrainHandle:
    """The slice of ``ServingSessionHandle`` the boot inbox drain touches.

    Its ``prompt`` signature names the fields it accepts so ``_run_owner_prompt``
    forwards the staged refs exactly as it would to the real handle.
    """

    def __init__(self, directory: Path) -> None:
        self._session = SimpleNamespace(
            transcript=SimpleNamespace(directory=directory), is_streaming=False
        )
        self.calls: list[dict[str, Any]] = []

    async def prompt(
        self,
        text: str,
        *,
        command_id: str | None = None,
        images: list[dict[str, Any]] | None = None,
        files: list[dict[str, Any]] | None = None,
        input_mode: str | None = None,
        input_path: str | None = None,
    ) -> str:
        self.calls.append(
            {
                "text": text,
                "command_id": command_id,
                "images": images,
                "files": files,
                "input_mode": input_mode,
                "input_path": input_path,
            }
        )
        return "prompt admitted"


@pytest.mark.asyncio
@pytest.mark.parametrize("inline_ui", [False, True])
async def test_a_cold_empty_first_prompt_is_queued_without_awaiting_the_boot(
    tmp_path: Path, inline_ui: bool, _isolated: list[tuple[Path, str]]
) -> None:
    """The incident path: the HTTP response arrives while the bind is parked.

    The route previously awaited ``admit_prompt`` -> ``_ensure_bound`` (a 30 s
    engage inside a 20 s client deadline). Here the bind is held open until the
    test has already read the 200 receipt, so an implementation that awaited the
    boot could not pass.
    """
    async with _ColdHarness(tmp_path) as harness:
        boot = _ParkedBoot()
        request_id = str(uuid.uuid4())
        body = {
            "request_id": request_id,
            "text": "what is on this screen?",
            "inline_ui": inline_ui,
            # The real composer always stamps this; typed (and unset) is the
            # only input provenance the inbox row can faithfully carry.
            "input_mode": "typed",
        }
        async with harness.pool.session(harness.session_id) as bridge:
            assert bridge.remote is not None
            assert bridge.remote.is_cold, "premise: brand-new empty session is cold"
            bridge.remote._ensure_bound = boot.bind_instance  # type: ignore[method-assign]

            started = time.perf_counter()
            response = await asyncio.wait_for(harness.post(body), DEADLOCK_GUARD_S)
            elapsed = time.perf_counter() - started

            assert response.status_code == 200, response.text
            result = response.json()["result"]
            assert result["status"] == "queued", result
            assert result["command_id"] == request_id
            assert result["duplicate"] is False
            assert result["detail"] == SPOOL_RECEIPT_PROMPT, result
            # The route answered BEFORE the parked boot could complete.
            assert not boot.release.is_set()
            await asyncio.wait_for(boot.entered.wait(), timeout=5)
            assert boot.calls == [False], "warm must run on the background envelope"
            assert elapsed < 10, f"queued receipt took {elapsed:.2f}s"

            # The durable row the boot drain reads.
            rows = peek_inbox(harness.directory)
            assert len(rows) == 1, rows
            row = rows[0]
            assert row.text == "what is on this screen?"
            assert row.source == SOURCE_USER
            assert row.wake is True
            assert row.command_id == request_id
            assert row.sender == {"input_surface": "desktop"}
            assert row.mode == "mailbox"
            assert row.inline_ui is inline_ui
            assert row.image_refs == () and row.file_refs == ()
            assert not (harness.directory / "transcript.jsonl").exists()

            # The wake supervisor was told about the owed turn, so a warm that
            # cannot outlive the bridge still has a raiser.
            assert (harness.root, harness.session_id) in _isolated

            # A retry of the same request replays the receipt; no second row
            # and no second warm.
            again = await asyncio.wait_for(harness.post(body), DEADLOCK_GUARD_S)
            assert again.status_code == 200, again.text
            replay = again.json()["result"]
            assert replay["status"] == "queued"
            assert replay["replayed"] is True
            assert len(peek_inbox(harness.directory)) == 1
            assert boot.calls == [False], "a replayed receipt must not warm again"

            boot.release.set()
            task = bridge.warm_task
            assert task is not None
            await asyncio.wait_for(task, timeout=5)


@pytest.mark.asyncio
async def test_image_and_file_refs_stage_like_the_busy_spool_and_the_boot_drain_delivers_them(
    tmp_path: Path,
) -> None:
    """The operator's screenshot survives: staged refs on the row, then the drain.

    The row carries the SAME ``image_refs``/``file_refs`` the busy-owner spool
    writes (a digest-only reference, never the image dropped), and the real
    boot drain (``process._drain_inbox_into``) hands them to the session prompt
    in the order and shape it would have received from a socket admission.
    """
    async with _ColdHarness(tmp_path) as harness:
        store = AttachmentStore(harness.root / "attachments")
        image_ref = store.put_bytes(_PNG, "image/png")
        file_ref = store.put_bytes(_PDF, "application/pdf")
        assert image_ref is not None and file_ref is not None

        boot = _ParkedBoot()
        request_id = str(uuid.uuid4())
        body = {
            "request_id": request_id,
            "text": "explain this screenshot",
            "images": [
                {
                    "digest": image_ref.digest,
                    "mime_type": "image/png",
                    "bytes": len(_PNG),
                    "origin_path": "/tmp/shot.png",
                }
            ],
            "files": [
                {
                    "digest": file_ref.digest,
                    "name": "report.pdf",
                    "mime_type": "application/pdf",
                    "bytes": len(_PDF),
                    "path": "/tmp/report.pdf",
                }
            ],
        }
        async with harness.pool.session(harness.session_id) as bridge:
            assert bridge.remote is not None
            bridge.remote._ensure_bound = boot.bind_instance  # type: ignore[method-assign]
            response = await asyncio.wait_for(harness.post(body), DEADLOCK_GUARD_S)
            assert response.status_code == 200, response.text
            assert response.json()["result"]["status"] == "queued"

            (row,) = peek_inbox(harness.directory)
            assert row.image_refs == (
                {
                    "digest": image_ref.digest,
                    "mime_type": "image/png",
                    "bytes": len(_PNG),
                    "origin_path": "/tmp/shot.png",
                },
            )
            expected_file = body["files"][0]
            assert row.file_refs == (expected_file,)
            assert store.get_bytes(image_ref.digest) == (_PNG, "image/png")

            obligation = read_spooled_turn(harness.root, harness.session_id)
            assert obligation is not None
            assert obligation["rows"] == 1
            assert obligation["cwd"] == str(harness.workspace)

            boot.release.set()
            task = bridge.warm_task
            assert task is not None
            await asyncio.wait_for(task, timeout=5)

            # THE BOOT DRAIN: the real process function against the inbox row.
            handle = _DrainHandle(harness.directory)
            delivered = await asyncio.wait_for(child_mod._drain_inbox_into(handle), 10)
            assert delivered == 1, delivered
            assert len(handle.calls) == 1, handle.calls
            call = handle.calls[0]
            assert call["text"] == "explain this screenshot"
            assert call["command_id"] == request_id
            assert call["images"] == list(row.image_refs)
            assert call["files"] == list(row.file_refs)
            assert peek_inbox(harness.directory) == [], "the boot drain consumed the row"
            assert read_spooled_turn(harness.root, harness.session_id) is None

            # The receipt still replays after the drain; no third delivery.
            again = await asyncio.wait_for(harness.post(body), DEADLOCK_GUARD_S)
            assert again.status_code == 200, again.text
            assert again.json()["result"]["replayed"] is True
            assert again.json()["result"]["status"] == "queued"
            assert len(handle.calls) == 1
            assert peek_inbox(harness.directory) == []


@pytest.mark.asyncio
async def test_the_real_boot_drain_runs_the_queued_first_prompt_with_image_and_document(
    tmp_path: Path,
) -> None:
    """The whole chain on the owner side: real inbox row -> real Session turn.

    The fake handle above pins the exact refs the drain hands over. This cell
    goes one step further with a REAL ``ServingSessionHandle``/``Session`` and a
    scripted model stream: the queued row is boot-drained into the first user
    turn, and the screenshot plus the PDF actually reach the model request --
    proving the staged store refs are resolvable by the next runtime, not just
    syntactically present in the row.
    """
    async with _ColdHarness(tmp_path) as harness:
        store = AttachmentStore(harness.root / "attachments")
        image_ref = store.put_bytes(_PNG, "image/png")
        file_ref = store.put_bytes(_PDF, "application/pdf")
        assert image_ref is not None and file_ref is not None
        request_id = str(uuid.uuid4())
        body = {
            "request_id": request_id,
            "text": "explain this screenshot",
            "images": [{"digest": image_ref.digest, "mime_type": "image/png"}],
            "files": [
                {
                    "digest": file_ref.digest,
                    "name": "report.pdf",
                    "mime_type": "application/pdf",
                }
            ],
        }
        boot = _ParkedBoot()
        async with harness.pool.session(harness.session_id) as bridge:
            assert bridge.remote is not None
            bridge.remote._ensure_bound = boot.bind_instance  # type: ignore[method-assign]
            response = await asyncio.wait_for(harness.post(body), DEADLOCK_GUARD_S)
            assert response.status_code == 200, response.text
            assert response.json()["result"]["status"] == "queued"
            boot.release.set()
            if bridge.warm_task is not None:
                await asyncio.wait_for(bridge.warm_task, timeout=5)

        # The next runtime boots over the same session directory and drains.
        stream = ScriptedStream([text_turn(f"reply {i}") for i in range(4)])
        session = build_session(harness.directory, stream, cwd=harness.workspace)
        handle = ServingSessionHandle(
            session, asyncio.get_running_loop(), cwd=str(harness.workspace)
        )
        try:
            delivered = await asyncio.wait_for(child_mod._drain_inbox_into(handle), 30)
            await asyncio.wait_for(_idle(session, handle), 30)
            assert delivered == 1, delivered
            assert peek_inbox(harness.directory) == []
            assert read_spooled_turn(harness.root, harness.session_id) is None
            rows = [
                message
                for message in session.history()
                if "explain this screenshot" in getattr(message, "text", "")
            ]
            assert len(rows) == 1, rows
            sent = [
                block
                for request in stream.requests
                for message in request.messages
                for block in (message.content if isinstance(message.content, list) else [])
            ]
            images = [block for block in sent if isinstance(block, ImageContent)]
            assert [base64.b64decode(block.data)[:8] for block in images] == [_PNG[:8]], images
            documents = [block for block in sent if isinstance(block, DocumentContent)]
            assert [block.filename for block in documents] == ["report.pdf"], documents
        finally:
            await handle.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["absent", "zero-byte"])
async def test_an_absent_or_zero_byte_transcript_is_still_a_new_conversation(
    tmp_path: Path, shape: str
) -> None:
    """The incident sessions had no transcript; a zero-byte file is the same fact."""
    async with _ColdHarness(tmp_path) as harness:
        if shape == "zero-byte":
            (harness.directory / "transcript.jsonl").write_bytes(b"")
        boot = _ParkedBoot()
        async with harness.pool.session(harness.session_id) as bridge:
            assert bridge.remote is not None
            bridge.remote._ensure_bound = boot.bind_instance  # type: ignore[method-assign]
            response = await asyncio.wait_for(
                harness.post({"request_id": str(uuid.uuid4()), "text": "first words"}),
                DEADLOCK_GUARD_S,
            )
            assert response.status_code == 200, response.text
            assert response.json()["result"]["status"] == "queued", response.text
            assert len(peek_inbox(harness.directory)) == 1
            boot.release.set()
            if bridge.warm_task is not None:
                await asyncio.wait_for(bridge.warm_task, timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["non-empty", "compressed"])
async def test_a_cold_existing_conversation_falls_through_to_direct_admission(
    tmp_path: Path, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-empty cold follow-ups stay on direct admission (NOT cold inbox queue):
    same ``_cold_queue_session_eligible`` predicate drives ``control_only=False``
    at the door and ``_queue_cold_first_prompt`` returning ``None``."""
    from local_operator.session.attached import AttachedSession

    async with _ColdHarness(tmp_path) as harness:
        journal = Transcript(harness.directory)
        await journal.append_message(Message.user("an earlier question"))
        if kind == "compressed":
            raw = (harness.directory / "transcript.jsonl").read_bytes()
            (harness.directory / "transcript.jsonl.gz").write_bytes(gzip.compress(raw))
            (harness.directory / "transcript.jsonl").unlink()

        body_model = desktop_sessions.Prompt(request_id=str(uuid.uuid4()), text="follow up")
        assert (
            await desktop_sessions._cold_queue_session_eligible(
                harness.root, harness.session_id, body_model
            )
            is False
        )

        seen_control: list[bool] = []
        real_session = DesktopSessions.session

        def spy_session(self: DesktopSessions, sid: str, *a: Any, **kw: Any) -> Any:
            seen_control.append(bool(kw.get("control_only")))
            return real_session(self, sid, *a, **kw)

        monkeypatch.setattr(DesktopSessions, "session", spy_session)
        boot = _ParkedBoot()
        monkeypatch.setattr(AttachedSession, "_ensure_bound", boot.bind_class)

        pending = asyncio.create_task(
            harness.post({"request_id": body_model.request_id, "text": "follow up"})
        )
        try:
            for _ in range(200):
                if seen_control:
                    break
                await asyncio.sleep(0.01)
            assert seen_control == [False], seen_control
            assert peek_inbox(harness.directory) == [], "non-empty follow-up was inbox-spooled"
        finally:
            boot.release.set()
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_prewarmed_runtime_record_and_pid_still_queue_subsecond(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _isolated: list[tuple[Path, str]]
) -> None:
    """Desktop prewarm publishes a runtime record/owner_pid before send: that must
    NOT push a cold viewer into blocking admit_prompt."""
    from local_operator.server.utils.desktop_sessions import DesktopSessionBridge
    from local_operator.session.attached import AttachedSession
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import LIVE_INBOX_CAPABILITY
    from tests.unit.session.test_ownerless_read import _record

    async with _ColdHarness(tmp_path) as harness:
        # A prewarmed runtime child (unlike a TUI host) advertises live-inbox-v1
        # on its published record; patch live_inbox_owner to None to model the
        # boot window where the viewer's drain has not been classified ready.
        rec = _record(harness.session_id, 59911, cwd=harness.workspace)
        rec.pid = 4242
        rec.capabilities = [*rec.capabilities, LIVE_INBOX_CAPABILITY]
        registry.publish(rec, harness.root)
        (harness.directory / ".session.pid").write_text("4242")
        monkeypatch.setattr(inbox_module, "live_inbox_owner", lambda *_a: None)

        admit_mock_calls: list[Any] = []

        async def forbidden_admit(self: Any, *a: Any, **k: Any) -> Any:
            admit_mock_calls.append((a, k))
            raise AssertionError("admit_prompt must not be called on cold inbox-first path")

        warm_calls: list[str] = []

        async def fake_warm(self: Any) -> str:
            warm_calls.append(self.session_id)
            return "warming"

        monkeypatch.setattr(AttachedSession, "admit_prompt", forbidden_admit)
        monkeypatch.setattr(DesktopSessionBridge, "warm", fake_warm)

        request_id = str(uuid.uuid4())
        started = time.perf_counter()
        response = await asyncio.wait_for(
            harness.post(
                {
                    "request_id": request_id,
                    "text": "send right after warmId prewarm",
                    "images": [],
                }
            ),
            DEADLOCK_GUARD_S,
        )
        elapsed = time.perf_counter() - started
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["status"] == "queued" and result["command_id"] == request_id, result
        assert result["detail"] == SPOOL_RECEIPT_PROMPT
        assert admit_mock_calls == []
        assert elapsed < 2.0, f"cold queue took {elapsed:.3f}s"
        (row,) = peek_inbox(harness.directory)
        assert row.command_id == request_id and row.source == SOURCE_USER
        assert len(warm_calls) == 1
        assert (harness.root, harness.session_id) in _isolated


@pytest.mark.asyncio
async def test_a_warm_reachable_owner_falls_through_to_direct_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Warm and ready local bridge: direct admit_prompt is fast and owns delivery."""
    from local_operator.session.attached import AttachedSession

    monkeypatch.setattr(AttachedSession, "owner_reachable", property(lambda self: True))
    monkeypatch.setattr(AttachedSession, "is_cold", property(lambda self: False))
    calls, admit = _admit_recorder()
    monkeypatch.setattr(AttachedSession, "admit_prompt", lambda self, text, **kw: admit(text, **kw))

    async with _ColdHarness(tmp_path) as harness:
        request_id = str(uuid.uuid4())
        response = await asyncio.wait_for(
            harness.post({"request_id": request_id, "text": "already warm"}),
            DEADLOCK_GUARD_S,
        )
        assert response.status_code == 200, response.text
        assert response.json()["result"]["status"] == "admitted"
        assert len(calls) == 1
        assert peek_inbox(harness.directory) == []


@pytest.mark.asyncio
async def test_a_stopped_session_keeps_the_blocking_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deliberate stop is not a cold start the route may queue or warm."""
    async with _ColdHarness(tmp_path) as harness:
        calls, admit = _admit_recorder()
        async with harness.pool.session(harness.session_id) as bridge:
            assert bridge.remote is not None
            bridge.remote._deliberate_stop = True
            monkeypatch.setattr(bridge.remote, "admit_prompt", admit)
            response = await asyncio.wait_for(
                harness.post({"request_id": str(uuid.uuid4()), "text": "resume?"}),
                DEADLOCK_GUARD_S,
            )
            assert response.status_code == 200, response.text
            assert response.json()["result"]["status"] == "admitted", response.text
            assert len(calls) == 1, calls
            assert peek_inbox(harness.directory) == []
            assert bridge.warm_task is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "extra", "expected"),
    [
        ("steer", {"mode": "steer"}, {"steer": True}),
        ("delivery-queue", {"delivery": "queue"}, {"delivery": "queue"}),
        ("delivery-both", {"delivery": "both"}, {"delivery": "both"}),
        (
            "audio",
            {"audio": [{"data_b64": base64.b64encode(b"RIFF").decode(), "mime_type": "audio/wav"}]},
            {"audio": [{"data_b64": base64.b64encode(b"RIFF").decode(), "mime_type": "audio/wav"}]},
        ),
        ("on-screen", {"on_screen": True}, {"on_screen": True}),
    ],
)
async def test_body_shapes_outside_the_narrow_queue_keep_todays_admission(
    tmp_path: Path,
    case: str,
    extra: dict[str, Any],
    expected: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Steer, pinned delivery, raw audio and on-screen directives stay off the cold queue.

    Each is either a mode the boot drain would alter or a payload the row cannot
    carry, so the request reaches ordinary admission unchanged.
    """
    async with _ColdHarness(tmp_path) as harness:
        calls, admit = _admit_recorder()
        async with harness.pool.session(harness.session_id) as bridge:
            assert bridge.remote is not None
            monkeypatch.setattr(bridge.remote, "admit_prompt", admit)
            response = await asyncio.wait_for(
                harness.post({"request_id": str(uuid.uuid4()), "text": "control", **extra}),
                DEADLOCK_GUARD_S,
            )
            assert response.status_code == 200, response.text
            assert response.json()["result"]["status"] == "admitted", (case, response.text)
            assert len(calls) == 1, (case, calls)
            for key, value in expected.items():
                assert calls[0].get(key) == value, (case, key, calls[0].get(key))
            assert peek_inbox(harness.directory) == [], case
            assert bridge.warm_task is None, case


@pytest.mark.asyncio
async def test_a_missing_image_digest_falls_back_instead_of_queueing_text_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never answer "queued" for a message whose picture could not be staged."""
    async with _ColdHarness(tmp_path) as harness:
        calls, admit = _admit_recorder()
        async with harness.pool.session(harness.session_id) as bridge:
            assert bridge.remote is not None
            monkeypatch.setattr(bridge.remote, "admit_prompt", admit)
            response = await asyncio.wait_for(
                harness.post(
                    {
                        "request_id": str(uuid.uuid4()),
                        "text": "look",
                        "images": [{"digest": "a" * 32, "mime_type": "image/png"}],
                    }
                ),
                DEADLOCK_GUARD_S,
            )
            assert response.status_code == 200, response.text
            assert response.json()["result"]["status"] == "admitted", response.text
            assert len(calls) == 1 and calls[0].get("images"), calls
            assert peek_inbox(harness.directory) == []
            assert bridge.warm_task is None


@pytest.mark.asyncio
async def test_a_spool_write_failure_falls_back_to_blocking_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unwritable spool must not become a "queued" receipt or a crash."""
    async with _ColdHarness(tmp_path) as harness:
        calls, admit = _admit_recorder()
        monkeypatch.setattr(inbox_module, "append_for_successor", lambda *_a, **_k: False)
        async with harness.pool.session(harness.session_id) as bridge:
            assert bridge.remote is not None
            monkeypatch.setattr(bridge.remote, "admit_prompt", admit)
            response = await asyncio.wait_for(
                harness.post({"request_id": str(uuid.uuid4()), "text": "hello"}),
                DEADLOCK_GUARD_S,
            )
            assert response.status_code == 200, response.text
            assert response.json()["result"]["status"] == "admitted", response.text
            assert len(calls) == 1, calls
            assert peek_inbox(harness.directory) == []
            assert bridge.warm_task is None


@pytest.mark.asyncio
async def test_a_peer_bridge_is_not_eligible_for_the_cold_queue(
    tmp_path: Path,
) -> None:
    """A peer's conversation is not a local cold start: helper refuses before any I/O."""
    async with _ColdHarness(tmp_path) as harness:
        async with harness.pool.session(harness.session_id) as bridge:
            assert bridge.remote is not None and bridge.remote.is_cold
            bridge.remote_row = cast(Any, SimpleNamespace(owner_device="other-machine"))
            result = await desktop_sessions._queue_cold_first_prompt(
                _fake_request(harness.root),
                harness.session_id,
                desktop_sessions.Prompt(request_id=str(uuid.uuid4()), text="peer hello"),
                bridge,
                inline_ui=False,
            )
            assert result is None
            assert peek_inbox(harness.directory) == []
            assert bridge.warm_task is None


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["dictated", "mixed", "dictated-stt"])
async def test_dictated_and_stt_prompts_queue_and_stt_is_claimed_once(
    tmp_path: Path, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dictated/mixed input_mode, input_path and stt_receipt_ids ride the spool safely."""
    extra: dict[str, Any]
    if case == "dictated":
        extra = {"input_mode": "dictated", "input_path": "provider_stt_radient"}
    elif case == "mixed":
        extra = {"input_mode": "mixed"}
    else:
        extra = {
            "input_mode": "dictated",
            "input_path": "provider_stt_radient",
            "stt_receipt_ids": ["stt-1"],
        }
    claim_calls: list[tuple[str, list[str], bool]] = []

    async def spy_claim(request: Any, session_id: str, body: Any, *, replay: bool = False) -> None:
        claim_calls.append((session_id, list(body.stt_receipt_ids), replay))

    monkeypatch.setattr(desktop_sessions, "_claim_stt", spy_claim)
    request_id = str(uuid.uuid4())
    body = {"request_id": request_id, "text": "dictated opener about invoices", **extra}

    async with _ColdHarness(tmp_path) as harness:
        boot = _ParkedBoot()
        admit_calls: list[Any] = []

        async def forbidden_admit(*a: Any, **k: Any) -> Any:
            admit_calls.append((a, k))
            raise AssertionError("dictated cold send must queue, not call admit_prompt")

        async with harness.pool.session(harness.session_id) as bridge:
            assert bridge.remote is not None
            monkeypatch.setattr(bridge.remote, "admit_prompt", forbidden_admit)
            bridge.remote._ensure_bound = boot.bind_instance  # type: ignore[method-assign]

            first = await asyncio.wait_for(harness.post(body), DEADLOCK_GUARD_S)
            assert first.status_code == 200, first.text
            assert first.json()["result"]["status"] == "queued", first.text
            assert admit_calls == []
            (row,) = peek_inbox(harness.directory)
            assert row.input_mode == extra["input_mode"]
            assert row.input_path == extra.get("input_path", "")
            assert row.command_id == request_id and row.source == SOURCE_USER and row.wake
            if case == "dictated-stt":
                assert claim_calls == [(harness.session_id, ["stt-1"], False)]
            else:
                assert claim_calls == []

            replay = await asyncio.wait_for(harness.post(body), DEADLOCK_GUARD_S)
            assert replay.json()["result"]["replayed"] is True
            assert len(peek_inbox(harness.directory)) == 1
            if case == "dictated-stt":
                # Exactly ONE replay=False acquisition; any replay repair uses
                # replay=True only (never acquires a new receipt).
                assert [c for c in claim_calls if not c[2]] == [
                    (harness.session_id, ["stt-1"], False)
                ]

        # The real inbox drain hands input_mode / input_path to handle.prompt.
        handle = _DrainHandle(harness.directory)
        delivered = await asyncio.wait_for(child_mod._drain_inbox_into(handle), 10)
        assert delivered == 1 and len(handle.calls) == 1, (delivered, handle.calls)
        assert handle.calls[0]["input_mode"] == extra["input_mode"]
        assert (handle.calls[0]["input_path"] or "") == (extra.get("input_path") or "")
        assert handle.calls[0]["command_id"] == request_id
        assert peek_inbox(harness.directory) == []


@pytest.mark.asyncio
async def test_a_live_inbox_owner_or_runtime_record_does_not_disqualify_cold_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cold/not-reachable bridge queues even with a live inbox record or pid on disk;
    only a warm, reachable, non-recovering bridge steps aside."""
    async with _ColdHarness(tmp_path) as harness:
        async with harness.pool.session(harness.session_id) as bridge:
            assert bridge.remote is not None and bridge.remote.is_cold
            request = _fake_request(harness.root)
            warmed: list[int] = []

            async def fake_warm() -> str:
                warmed.append(1)
                return "warming"

            monkeypatch.setattr(bridge, "warm", fake_warm)
            monkeypatch.setattr(
                inbox_module,
                "live_inbox_owner",
                lambda _root, _sid: SimpleNamespace(pid=4242, capabilities=()),
            )
            from local_operator.session.runtime.types import LIVE_INBOX_CAPABILITY

            monkeypatch.setattr(
                attach_client,
                "find_runtime_record",
                lambda _root, _sid, **_k: (
                    SimpleNamespace(pid=7, capabilities=(LIVE_INBOX_CAPABILITY,)),
                    7,
                ),
            )
            for tag in ("live-owner", "record-and-pid"):
                body = desktop_sessions.Prompt(request_id=str(uuid.uuid4()), text=f"hello {tag}")
                result = await desktop_sessions._queue_cold_first_prompt(
                    request, harness.session_id, body, bridge, inline_ui=False
                )
                assert result is not None and result["status"] == "queued", result
            assert len(peek_inbox(harness.directory)) == 2
            for _ in range(100):
                if len(warmed) == 2:
                    break
                await asyncio.sleep(0.02)
            assert len(warmed) == 2


@pytest.mark.asyncio
async def test_without_an_sse_holder_the_held_warm_delivers_and_releases_the_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-1: with NO SSE viewer and no external bridge holder, the route's
    own ``bridge.release()`` on request exit must NOT cancel ``warm_task``.

    Uses the REAL ``DesktopSessionBridge`` acquire/release/_detach/warm_task
    lifecycle and REAL ``bridge.warm()``; fakes ONLY ``remote.warm_runtime()``
    (gated on an event so the request returns while warm is still in flight,
    proving ``users`` stays >0 via the held reference, then drains the row).
    """
    from local_operator.session.attached import AttachedSession

    cancelled: list[bool] = []
    warm_started = asyncio.Event()
    allow_finish = asyncio.Event()

    async with _ColdHarness(tmp_path) as harness:
        request_id = str(uuid.uuid4())

        async def fake_warm_runtime(self: AttachedSession, *a: Any, **kw: Any) -> None:
            warm_started.set()
            try:
                await asyncio.wait_for(allow_finish.wait(), timeout=15)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
            for r in list(peek_inbox(harness.directory)):
                inbox_module.remove_owner_row(harness.directory, r.command_id)

        monkeypatch.setattr(AttachedSession, "warm_runtime", fake_warm_runtime)
        response = await asyncio.wait_for(
            harness.post({"request_id": request_id, "text": "from a probe with no viewer"}),
            DEADLOCK_GUARD_S,
        )
        assert response.status_code == 200, response.text
        assert response.json()["result"]["status"] == "queued", response.text
        await asyncio.wait_for(warm_started.wait(), timeout=5)

        bridge = harness.pool.bridges[harness.session_id]
        assert bridge.users >= 1, f"bridge ref dropped before delivery: users={bridge.users}"
        assert bridge.warm_task is not None and not bridge.warm_task.cancelled()
        assert cancelled == [], "warm_runtime was cancelled on request release without SSE"

        allow_finish.set()
        for _ in range(250):
            if bridge.users == 0 and not desktop_sessions._COLD_QUEUE_WARM_TASKS:
                break
            await asyncio.sleep(0.02)
        assert cancelled == []
        assert peek_inbox(harness.directory) == []
        assert bridge.users == 0, f"leaked bridge ref after delivery: {bridge.users}"


@pytest.mark.asyncio
async def test_boot_transition_queue_holds_real_bridge_until_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_queue_or_refuse`` boot_transition arm holds the bridge ref across the
    caller's release (real bridge lifecycle, fake only warm_runtime)."""
    from types import SimpleNamespace

    from local_operator.session.attached import (
        AttachedSession,
        RuntimeUnresponsiveError,
    )
    from local_operator.session.runtime.types import LIVE_INBOX_CAPABILITY

    cancelled: list[bool] = []
    warm_started = asyncio.Event()
    allow_finish = asyncio.Event()

    async with _ColdHarness(tmp_path) as harness:
        body = desktop_sessions.Prompt(request_id=str(uuid.uuid4()), text="boot transition row")
        (harness.directory / ".session.pid").write_text("4242")
        monkeypatch.setattr(
            "local_operator.session.runtime.inbox.live_inbox_owner", lambda *_a: None
        )
        monkeypatch.setattr(
            attach_client,
            "find_runtime_record",
            lambda *_a, **_k: (
                SimpleNamespace(pid=4242, capabilities=(LIVE_INBOX_CAPABILITY,)),
                4242,
            ),
        )

        async def fake_warm_runtime(self: AttachedSession, *a: Any, **kw: Any) -> None:
            warm_started.set()
            try:
                await asyncio.wait_for(allow_finish.wait(), timeout=15)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
            for r in list(peek_inbox(harness.directory)):
                inbox_module.remove_owner_row(harness.directory, r.command_id)

        monkeypatch.setattr(AttachedSession, "warm_runtime", fake_warm_runtime)
        async with harness.pool.session(harness.session_id, control_only=True) as bridge:
            out = await desktop_sessions._queue_or_refuse(
                _fake_request(harness.root),
                harness.session_id,
                body,
                RuntimeUnresponsiveError("owner is still starting"),
                bridge=bridge,
            )
            assert out["status"] == "queued"
            await asyncio.wait_for(warm_started.wait(), timeout=5)

        # Caller (route stand-in) released its ref and NO SSE is open.
        bridge = harness.pool.bridges[harness.session_id]
        assert bridge.users >= 1, "boot_transition hold dropped with caller release"
        assert cancelled == []
        assert len(peek_inbox(harness.directory)) == 1

        allow_finish.set()
        for _ in range(250):
            if bridge.users == 0 and not desktop_sessions._COLD_QUEUE_WARM_TASKS:
                break
            await asyncio.sleep(0.02)
        assert cancelled == []
        assert peek_inbox(harness.directory) == []
        assert bridge.users == 0


@pytest.mark.asyncio
async def test_cold_queue_excludes_attachment_and_prebinding_sidecars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``attachment.json`` (team OR agent, or unreadable) and half-written
    ``local-team-binding.json`` stay on direct admission; prewarm record WITH
    ``live-inbox-v1`` on a clean empty chat still queues."""
    from types import SimpleNamespace

    from local_operator.session.runtime.types import LIVE_INBOX_CAPABILITY

    async with _ColdHarness(tmp_path) as harness:
        req = SimpleNamespace(
            app=SimpleNamespace(
                state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=harness.root))
            )
        )

        async def eligible_now(text: str) -> bool:
            return await desktop_sessions._cold_queue_session_eligible(
                harness.root,
                harness.session_id,
                desktop_sessions.Prompt(request_id=str(uuid.uuid4()), text=text),
            )

        assert await eligible_now("clean new chat") is True

        cases = [
            ("team", {"team": "lopdev", "agent": "", "goal": ""}),
            ("agent", {"team": "", "agent": "researcher", "goal": ""}),
        ]
        for label, payload in cases:
            (harness.directory / "attachment.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            assert await eligible_now(label) is False, label

            async with harness.pool.session(harness.session_id, control_only=True) as bridge:
                out = await desktop_sessions._queue_cold_first_prompt(
                    cast(Any, req),
                    harness.session_id,
                    desktop_sessions.Prompt(request_id=str(uuid.uuid4()), text=label),
                    bridge,
                    inline_ui=False,
                )
            assert out is None, label
            assert peek_inbox(harness.directory) == []

        (harness.directory / "attachment.json").write_text("{broken", encoding="utf-8")
        assert await eligible_now("corrupt attachment") is False
        (harness.directory / "attachment.json").unlink()

        (harness.directory / "local-team-binding.json").write_text(
            json.dumps({"name": "lopdev"}), encoding="utf-8"
        )
        assert await eligible_now("half binding") is False
        (harness.directory / "local-team-binding.json").unlink()

        # Clean empty transcript + prewarm record with live-inbox-v1 IS eligible.
        monkeypatch.setattr(
            attach_client,
            "find_runtime_record",
            lambda *_a, **_k: (
                SimpleNamespace(pid=4242, capabilities=(LIVE_INBOX_CAPABILITY,)),
                4242,
            ),
        )
        monkeypatch.setattr(
            "local_operator.session.runtime.inbox.live_inbox_owner", lambda *_a: None
        )
        assert await eligible_now("prewarmed clean chat") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,watch", [("team", False), ("team", True), ("agent", False)])
async def test_new_target_prompt_does_not_wait_for_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, watch: bool
) -> None:
    from local_operator.agents import AgentRegistry
    from local_operator.session.attached import AttachedSession
    from local_operator.session.session import Session
    from local_operator.teams import TeamEditFields, TeamRegistry
    from tests.e2e.harness import TEST_MODEL

    teams = TeamRegistry(tmp_path)
    team = teams.create_team(TeamEditFields(name="probe-team", manager="manager"))
    target = {"kind": kind, "name": team.name if kind == "team" else "manager"}
    async with _ColdHarness(tmp_path) as harness:
        assert harness.client is not None
        created = await harness.client.post(
            "/v1/desktop/sessions",
            json={
                "request_id": str(uuid.uuid4()),
                "cwd": str(harness.workspace),
                "target": target,
            },
        )
        assert created.status_code == 200, created.text
        harness.session_id = created.json()["result"]["session_id"]
        store = AttachmentStore(harness.root / "attachments")
        image = store.put_bytes(_PNG, "image/png")
        document = store.put_bytes(_PDF, "application/pdf")
        assert image is not None and document is not None
        body = {
            "request_id": str(uuid.uuid4()),
            "text": "explain this screenshot",
            "input_mode": "dictated" if kind == "team" else "typed",
            "images": [{"digest": image.digest, "mime_type": "image/png"}],
            "files": [{"digest": document.digest, "name": "report.pdf"}],
        }
        boot = _ParkedBoot()

        async def bind(remote: AttachedSession, *, foreground: bool = True) -> None:
            await boot.bind_instance(foreground=foreground)

        monkeypatch.setattr(AttachedSession, "_ensure_bound", bind)

        viewer = harness.pool.session(harness.session_id) if watch else nullcontext()
        try:
            async with viewer as bridge:
                if bridge is not None:
                    watcher = bridge.subscribe()
                    await bridge.watch(watcher.id, visible=True, can_notify=True)
                    await asyncio.wait_for(boot.entered.wait(), 5)
                with monkeypatch.context() as publishing:
                    if watch:
                        # A published owner doesn't imply /watch has finished syncing.
                        from local_operator.session.runtime.types import (
                            INBOX_TARGET_CAPABILITY,
                            LIVE_INBOX_CAPABILITY,
                        )

                        record = SimpleNamespace(
                            pid=4242,
                            session_id=harness.session_id,
                            capabilities=(LIVE_INBOX_CAPABILITY, INBOX_TARGET_CAPABILITY),
                        )
                        publishing.setattr(
                            attach_client, "find_runtime_record", lambda *_: (record, 4242)
                        )
                        publishing.setattr(inbox_module, "live_inbox_owner", lambda *_: record)
                    response = await asyncio.wait_for(harness.post(body), DEADLOCK_GUARD_S)
                assert response.status_code == 200, response.text
                result = response.json()["result"]
                assert result["status"] == "queued"
                assert result["command_id"] == body["request_id"]
                assert read_spooled_turn(harness.root, harness.session_id) is not None
                rows = peek_inbox(harness.directory)
                assert len(rows) == 1
                assert rows[0].input_mode == body["input_mode"]
                assert rows[0].image_refs[0]["digest"] == image.digest
                assert rows[0].file_refs[0]["digest"] == document.digest
            replay = await harness.post(body)
            assert replay.json()["result"]["replayed"] is True
            assert len(peek_inbox(harness.directory)) == 1
            await asyncio.wait_for(boot.entered.wait(), 5)
            assert boot.calls == [False]
            conflict = await harness.post({**body, "text": "different request"})
            assert conflict.status_code == 409
        finally:
            boot.release.set()

        stream = ScriptedStream([text_turn(f"first response {i}") for i in range(5)])

        def owner() -> ServingSessionHandle:
            session = Session(
                model=TEST_MODEL,
                stream_fn=stream,
                tools=[],
                transcript=Transcript(harness.directory),
                system_blocks_provider=lambda *_: [],
                cwd=str(harness.workspace),
                agent_registry=AgentRegistry(tmp_path),
                team_registry=teams,
            )
            return ServingSessionHandle(
                session, asyncio.get_running_loop(), cwd=str(harness.workspace)
            )

        if watch:
            # The next owner has an entirely valid *different* target. Neither
            # the prompt nor its image may be consumed there, even as a steer.
            from local_operator.resume import bind_session_attachment

            other = teams.create_team(TeamEditFields(name="other-team", manager="manager"))
            assert bind_session_attachment(
                harness.directory, team=other.name, agent="", root=tmp_path
            )
        handle = owner()
        try:
            if watch:
                assert handle._session.active_team_name == other.name
                assert not handle._session._run_spooled_owner_prompt(rows[0], seen=set())
                assert await child_mod._drain_inbox_into(handle, live=True) == 0
                assert len(peek_inbox(harness.directory)) == 1
                assert read_spooled_turn(tmp_path, harness.session_id) is not None
                assert not stream.requests
                # Re-attaching the original team on the same live owner repairs
                # the mismatch. No resubmission or fresh runtime is necessary.
                handle._session.attach_team(team)
            assert await child_mod._drain_inbox_into(handle, live=watch) == 1
            await asyncio.wait_for(_idle(handle._session, handle), 30)
            assert handle._session.active_team_name == (team.name if kind == "team" else "")
            assert handle._session.active_agent == "manager"
            users = [row for row in handle._session.history() if getattr(row, "role", "") == "user"]
            assert len(users) == 1 and users[0].input_mode == body["input_mode"]
            assert any(isinstance(part, ImageContent) for part in users[0].content)
            assert any(isinstance(part, DocumentContent) for part in users[0].content)
            assert not peek_inbox(harness.directory)
            assert read_spooled_turn(tmp_path, harness.session_id) is None
            after = await harness.post(body)
            assert after.status_code == 200, after.text
            assert after.json()["result"]["replayed"] is True
            assert not peek_inbox(harness.directory)
        finally:
            await handle.dispose()


def test_a_booting_or_published_reader_must_enforce_target_pins(tmp_path: Path) -> None:
    from local_operator.session.runtime import journal
    from local_operator.session.runtime.types import LIVE_INBOX_CAPABILITY

    compatible = desktop_sessions._target_reader_compatible
    sid, pid = "0123456789ab", 4242
    older = SimpleNamespace(pid=pid, session_id=sid, capabilities=[LIVE_INBOX_CAPABILITY])
    assert not compatible(tmp_path, sid, None, pid)
    path = journal.write_boot_record(sid, None, root=tmp_path, pid=pid)
    assert compatible(tmp_path, sid, None, pid)
    assert not compatible(tmp_path, sid, older, pid)
    assert not compatible(tmp_path, "0123456789ac", None, pid)
    path.write_text(json.dumps(journal.BootRecord(pid=pid, session_id=sid).to_json()))
    assert not compatible(tmp_path, sid, None, pid)


@pytest.mark.asyncio
async def test_checked_create_cannot_fast_queue_a_resume_or_changed_authority(
    tmp_path: Path,
) -> None:
    from local_operator.network.move_team import LOCAL_BINDING_NAME
    from local_operator.teams import TeamEditFields, TeamRegistry

    teams = TeamRegistry(tmp_path)
    team = teams.create_team(TeamEditFields(name="probe-team", manager="manager"))
    async with _ColdHarness(tmp_path) as harness:
        sid = await harness.pool.create(
            str(harness.workspace), target={"kind": "team", "name": team.name}
        )
        directory = tmp_path / "sessions" / sid
        hint = harness.pool.first_prompt_targets[sid]
        eligible = desktop_sessions._cold_queue_conversation_eligible
        assert eligible(directory, hint)
        assert not eligible(directory)  # another pool, even with complete journals
        binding = directory / LOCAL_BINDING_NAME
        original = binding.read_bytes()
        binding.unlink()
        assert not eligible(directory, hint)  # pre-binding must migrate synchronously
        binding.write_bytes(original)
        stamp = directory / "mesh.json"
        stamp.write_text("{}")
        assert not eligible(directory, hint)
        stamp.unlink()
        team.instructions = "another brief"
        assert teams.save_team(team).instructions == "another brief"
        assert not eligible(directory, hint)
        assert binding.read_bytes() == original  # no re-derivation by HTTP
        assert not peek_inbox(directory)


@pytest.mark.asyncio
async def test_an_in_flight_watch_warm_is_joined_not_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The existing ``/watch`` warm is joined, not replaced.

    A brand-new pane's visible watch lease can arm a warm before the first
    prompt. The route then calls ``bridge.warm()``, which must recognise the
    in-flight engage and start no second task (``warm_task`` is unchanged).
    """
    async with _ColdHarness(tmp_path) as harness:
        boot = _ParkedBoot()
        async with harness.pool.session(harness.session_id) as bridge:
            assert bridge.remote is not None
            bridge.remote._ensure_bound = boot.bind_instance  # type: ignore[method-assign]
            # Arm the watch-lease warm exactly as /watch does.
            watcher = bridge.subscribe()
            await bridge.watch(watcher.id, visible=True, can_notify=True)
            await _until(
                lambda: bridge.warm_task is not None,
                why="a live visible lease did not start a warm",
            )
            first = bridge.warm_task
            assert first is not None
            await asyncio.wait_for(boot.entered.wait(), timeout=5)

            response = await asyncio.wait_for(
                harness.post({"request_id": str(uuid.uuid4()), "text": "first"}),
                DEADLOCK_GUARD_S,
            )
            assert response.status_code == 200, response.text
            assert response.json()["result"]["status"] == "queued"
            assert bridge.warm_task is first, "the in-flight watch warm must be joined"
            assert len(peek_inbox(harness.directory)) == 1

            boot.release.set()
            await asyncio.wait_for(first, timeout=5)
