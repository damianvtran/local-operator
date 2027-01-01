"""Headless Computer voice turn: uploaded bytes to an observed foreground change.

Run with pytest -m e2e -n0 -s tests/e2e/test_computer_voice_action_e2e.py.
The WAV, transcription, model responses and desktop are synthetic. Everything
between those boundaries uses the desktop HTTP routes, attached runtime,
ComputerSession, policy, tool and companion protocol. No mic, display or paid
provider is needed. The fixture has automatic tool approval but no exceptions
to app policy. Time the effect separately from admission and the HUD.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import secrets
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import pytest

from local_operator.analytics import recorder
from local_operator.analytics.model import CallSnapshot
from local_operator.analytics.store import AnalyticsStore
from local_operator.computer_use.backend import ComputerHostClient
from local_operator.computer_use.dual_process import TurnActionLedger
from local_operator.computer_use.policy import ComputerPolicyStore
from local_operator.computer_use.session import ComputerSession
from local_operator.computer_use.tool import build_computer_tool
from local_operator.harness.types import (
    ComputerHudDisplayEvent,
    ModelSpec,
    StreamEndEvent,
    StreamStartEvent,
    StreamTextDelta,
)
from local_operator.providers import model_fast_tier, model_tiers
from local_operator.providers.model_tiers import (
    ProviderModelTierResolver,
    ResolvedModelTiers,
    TierTarget,
    reflex_candidates,
)
from local_operator.session.runtime.inbox import SPOOL_RECEIPT_LIVE, peek_inbox
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.transcript import Transcript
from local_operator.stt import AudioPath, SttOutcome
from scripts.bench_computer_live import (
    _create_runtime_session,
    _pump_events,
    _Roots,
    _write_config,
)
from scripts.bench_computer_v2 import APP_MAIL, APP_NOTES, FakeCompanion

pytestmark = pytest.mark.e2e


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["idle", "resumed", "resumed_pending", "steer", "blocked", "missing_roster"]
)
async def test_computer_audio_reaches_app_before_background_response(
    headless_tui_env: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    root = headless_tui_env.resolve()
    monkeypatch.setenv("HOME", str(root.parent))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)
    token = secrets.token_hex(32)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    _write_config(root, hosting="test", model_name="mock")

    # The server normally keeps both daemons for the life of the process.
    # Each case has its own disposable root. Avoid retaining its inbox or
    # recording synthetic turns, and restore any existing recorder on exit.
    monkeypatch.setattr(
        "local_operator.notifications.items.warm_shared_project_registry", lambda root: None
    )
    silent = recorder.AnalyticsRecorder()
    silent.close()
    monkeypatch.setattr(recorder, "_recorder", silent)

    def no_launch(*args: Any, **kwargs: Any) -> None:
        pytest.fail("a lost fixture must never launch the host companion")

    monkeypatch.setattr(ComputerHostClient, "launch_verified_companion", no_launch)
    if case == "blocked":
        ComputerPolicyStore(root).block_app(APP_MAIL)
    companion = FakeCompanion(root)
    companion.roster_unavailable = case == "missing_roster"
    # Place Mail well beyond the first screenful. A canned answer independent
    # of the information actually shown to the fast model hides roster bugs.
    companion.extra_apps = [
        {
            "app_id": f"com.example.App{i}",
            "name": f"App{i}",
            "pid": 5000 + i,
            "frontmost": False,
            "windows": [],
        }
        for i in range(14)
    ]
    audio = io.BytesIO()
    with wave.open(audio, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(b"\x01\x00\xff\xff" * 8000)
    utterance = "Go to Mail"
    transcript_times: list[float] = []

    async def transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        assert path.read_bytes() == audio.getvalue()
        transcript_times.append(time.perf_counter())
        return SttOutcome(text=utterance, path=AudioPath.PROVIDER_STT_GROQ, attempts=())

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", transcribe)
    # In a fresh process the in-memory bench is empty. A resumed session
    # already tried this provider chain twice before it was detached.
    history = {
        "unavailable": ("openai", "ProviderError", 718),
        "unavailable2": ("openai", "ProviderError", 293),
        "slow": ("openai", "CancelledError", 1501),
        "fast": ("openrouter", "stop", 890),
    }
    large = TierTarget("test", "mock", source="session_default")
    resumed = case in ("resumed", "resumed_pending")
    if resumed:
        # Exercise the resolver with a cold aggregator catalogue. Its working
        # route exists only on the eligible mini roster, which also overlaps
        # the first provider's metadata. Never consult the host's accounts.
        listing = tuple(
            model_fast_tier.ModelMetadata(
                provider=provider,
                model_id=name,
                supports_vision=True,
                supports_tools=True,
                tier_hint="fast" if name != "slow" else None,
            )
            for name, (provider, _, _) in history.items()
            if provider == "openai"
        )
        monkeypatch.setattr(
            model_fast_tier,
            "provider_model_metadata",
            lambda provider, **kw: listing if provider == "openai" else (),
        )
        monkeypatch.setattr(
            model_tiers,
            "MINI_TIER_ROSTER",
            {"openai": (("slow", "low"),), "openrouter": (("fast", "none"),)},
        )
        monkeypatch.setattr(ProviderModelTierResolver, "_provider_credentials", lambda *_: [])
        monkeypatch.setattr(
            ProviderModelTierResolver,
            "_has_env_or_secret",
            lambda _, provider, memo: provider in {"openai", "openrouter"},
        )
    else:
        tiers = ResolvedModelTiers(
            large=large, fast=TierTarget("test", "fast"), mid=None, mini=None
        )
        monkeypatch.setattr(ComputerSession, "resolve_model_tiers", lambda _: tiers)
    monkeypatch.setattr(
        TierTarget, "to_model_spec", lambda t: ModelSpec(provider=t.provider, model_id=t.model_id)
    )
    # The fast loop can finish and retire session.active_ledger before the
    # HTTP client resumes. Capture this take's ledger at its ACK, while the
    # session still owns it, so later assertions see even a short-lived turn.
    take_ack: asyncio.Future[tuple[TurnActionLedger, float]] = (
        asyncio.get_running_loop().create_future()
    )
    reflex_requests: list[tuple[float, str]] = []

    def on_event(event: Any) -> None:
        if (
            isinstance(event, ComputerHudDisplayEvent)
            and event.state == "ack"
            and event.await_settlement
            and not take_ack.done()
        ):
            active = session.active_ledger
            if (
                active is not None
                and active.utterance == utterance
                and active.turn_id == event.turn_id
                and active.generation == event.generation
            ):
                take_ack.set_result((active, time.perf_counter()))

    release_background = asyncio.Event()
    background_started = asyncio.Event()
    background_stopped = asyncio.Event()
    background_calls: list[tuple[str, float]] = []
    opened_after_focus: list[float] = []
    turn_opened = asyncio.Event()
    focus_reply: list[float] = []

    if case == "resumed_pending":
        # The host changes foreground before its HTTP reply reaches the tool.
        # Reproduce a backend turn opening in that gap without delaying the
        # effect or bypassing the real companion, lease and policy checks.
        apps = ComputerHostClient.apps

        async def hold_focus_reply(client: ComputerHostClient, **kwargs: Any) -> dict[str, Any]:
            result = await apps(client, **kwargs)
            if kwargs["operation"] == "focus":
                await asyncio.wait_for(background_started.wait(), timeout=6)
                focus_reply.append(time.perf_counter())
            return result

        monkeypatch.setattr(ComputerHostClient, "apps", hold_focus_reply)

    async def stream(request: Any, signal: Any = None):
        if request.purpose != "computer_reflex":
            background_calls.append((request.purpose, time.perf_counter()))
        yield StreamStartEvent()
        if request.purpose == "computer_reflex":
            prompt = str(request.messages[-1].content)
            reflex_requests.append((time.perf_counter(), prompt))
            if resumed:
                provider, outcome, duration = history[request.model.model_id]
                assert request.model.provider == provider
                await asyncio.sleep(duration / 1000)
                if outcome != "stop":
                    raise RuntimeError("model unavailable")
            decision: dict[str, Any] = {"intent_class": "delegate_or_plan"}
            if utterance in prompt and APP_MAIL in prompt and request.model.model_id == "fast":
                decision = dict(
                    intent_class="safe_immediate_action",
                    action_kind="focus_app",
                    confidence=0.99,
                    needs_system2=False,
                    target_app_id=APP_MAIL,
                    hud_text="Mail focused.",
                )
            yield StreamTextDelta(delta=json.dumps(decision))
        else:
            # An acknowledgment or a claim by the slow loop cannot pass this
            # check. The app must change before it is allowed to answer.
            background_started.set()
            try:
                while not release_background.is_set():
                    if signal is not None and signal.aborted:
                        return
                    await asyncio.sleep(0.02)
            finally:
                if not release_background.is_set():
                    background_stopped.set()
            answer = "Done." if companion.focus_changes else "I could not switch apps."
            yield StreamTextDelta(delta=answer)
        yield StreamEndEvent(stop_reason="stop")

    roots = _Roots(root.parent, root, workspace, root.parent, root)
    client, client_cm, server, serving, listener = await _create_runtime_session(roots, token)
    runtime = handle = pump = inbox = None
    stop_inbox = asyncio.Event()
    queued = asyncio.Event()
    host = ComputerHostClient(root)
    try:
        companion.start()
        opening = time.perf_counter()
        created = await client.post(
            "/v1/desktop/computer/session",
            json={"binding": "default", "create": True, "cwd": str(workspace)},
        )
        assert created.status_code == 200, created.text
        sid = created.json()["result"]["session_id"]
        if resumed:
            # Exercise the real store and pre-turn metadata refresh. Holding
            # only the slow stream open would hide an admission-time stall.
            calls = [
                CallSnapshot(
                    ts_ms=time.time_ns() // 1_000_000 - age_ms,
                    session_id=sid,
                    provider=provider,
                    model_id=model_id,
                    purpose="computer_reflex",
                    outcome=outcome,
                    duration_ms=duration,
                    ok=outcome == "stop",
                    priced=True,
                    input_tokens=0,
                    output_tokens=0,
                    reasoning_tokens=0,
                    cache_read_tokens=0,
                    cache_write_tokens=0,
                    context_tokens=0,
                )
                for age_ms in (86_400_000, 3_600_000)
                for model_id, (provider, outcome, duration) in history.items()
            ]
            with contextlib.closing(AnalyticsStore(root / "analytics.db")) as store:
                assert store.record_batch(calls) == len(calls)

            async def wait_at_turn_open(model: ModelSpec) -> None:
                async with asyncio.timeout(6):
                    # In the confirmed case S1 must finish the receipt before
                    # the turn opens. In the pending case only the foreground
                    # has changed, so S2 may start before S1 can preempt it.
                    active, _ = await asyncio.shield(take_ack)
                    while not companion.focus_changes or (
                        case == "resumed" and not active.receipts
                    ):
                        await asyncio.sleep(0.01)
                opened_after_focus.append(time.perf_counter())
                turn_opened.set()

            monkeypatch.setattr(stream, "resolve_context_model", wait_at_turn_open, raising=False)
        directory = root / "sessions" / sid
        tool = build_computer_tool(None)
        assert tool is not None
        session = ComputerSession(
            transcript=Transcript(directory),
            model=large.to_model_spec(),
            stream_fn=stream,
            tools=[tool],
            system_blocks_provider=lambda *_: [],
            cwd=str(workspace),
        )
        if case == "resumed":
            # PR #6210 moved ``_refresh_context_metadata`` (``resolve_context_model``)
            # past ``admitted.set_result(None)`` so send(200) never blocks on
            # metadata refresh. Hold ``_open_owed_reply_run`` (which runs before
            # admission completes) on the first turn so the 500ms live ack
            # timeout expires and exercises the spool + live-inbox drain path.
            original_open = session._open_owed_reply_run
            held_admission = False

            async def hold_before_admission() -> None:
                nonlocal held_admission
                if not held_admission:
                    held_admission = True
                    await asyncio.wait_for(queued.wait(), timeout=6)
                await original_open()

            monkeypatch.setattr(session, "_open_owed_reply_run", hold_before_admission)
        session.subscribe(on_event)
        session._tier_resolver = ProviderModelTierResolver(config_dir=root)
        session.set_conversation_name("Computer voice", user_set=True)
        handle = ServingSessionHandle(
            session,
            asyncio.get_running_loop(),
            cwd=str(workspace),
            config_dir=root,
            auto_approve=True,
        )
        if case == "resumed":
            # The upload route normally allows 15s. Use live speech's actual
            # 500ms acknowledgment budget and its live owner-inbox fallback.
            # Both transports must resolve this take to one action.
            from local_operator.server.routes import desktop_voice
            from local_operator.session.runtime import process

            admit = desktop_voice._admit

            async def admit_live(*args: Any, **kwargs: Any) -> dict[str, Any]:
                return await admit(
                    *args, **kwargs, owner_ack_timeout_s=desktop_voice._LIVE_OWNER_ACK_TIMEOUT_S
                )

            monkeypatch.setattr(desktop_voice, "_admit", admit_live)
            handle.live_inbox_drain = True
            inbox = asyncio.create_task(process._watch_live_inbox(handle, stop_inbox))
        runtime = RuntimeServer(handle, kind="daemon")
        await runtime.start_in_process()
        (directory / ".session.pid").write_text(str(os.getpid()))
        frames: list[dict[str, Any]] = []
        pump = asyncio.create_task(
            _pump_events(client, f"/v1/desktop/sessions/{sid}/events", frames)
        )
        async with asyncio.timeout(60):  # Deadlock guard, not a latency assertion.
            while not any(frame["type"] == "snapshot" for frame in frames):
                await asyncio.sleep(0.02)
        enabled = await client.post("/v1/desktop/voice", json={"op": "enable", "session_id": sid})
        assert enabled.status_code == 200, enabled.text
        assert (await host.status(session_id=sid)).frontmost_app_id == APP_NOTES
        setup_ms = (time.perf_counter() - opening) * 1000
        if case == "steer":
            # A genuine first take keeps the owner's turn streaming. Wait for
            # its projection too, since this is how the voice route chooses
            # between prompting and steering.
            from local_operator.server.app import app

            prior = await client.post(
                "/v1/desktop/voice/utterance",
                data={"session_id": sid, "request_id": str(uuid.uuid4()), "text": "Plan a trip"},
            )
            assert prior.status_code == 200, prior.text
            async with asyncio.timeout(60):
                await background_started.wait()
                while not (
                    reflex_requests and app.state.desktop_sessions.bridges[sid].remote.is_streaming
                ):
                    await asyncio.sleep(0.02)
        if case == "steer" or resumed:
            # Only warm cases fire the desktop's speech-onset request. The
            # idle case measures the first take immediately after enable.
            if resumed:
                # A deployed desktop facade and its runtime are separate
                # processes. No in-process controller/session can satisfy this
                # call: it must reach the already attached owner over the wire.
                monkeypatch.setattr(
                    "local_operator.session.session.find_live_session", lambda _: None
                )
                monkeypatch.setattr(
                    "local_operator.server.routes.desktop_computer.list_live_controllers",
                    lambda **_: [],
                )
                assert not reflex_requests
            before = len(companion.wire("/apps"))
            onset = await client.post("/v1/desktop/computer/prewarm", json={})
            assert onset.status_code == 200 and onset.json()["result"]["prewarmed"], onset.text
            cache = session._desktop_context_cache
            assert cache is not None
            async with asyncio.timeout(60):
                while (resumed and len(companion.wire("/apps")) <= before) or not (
                    (snap := cache.peek()) and (APP_MAIL, "Mail") in snap.running_apps
                ):
                    await asyncio.sleep(0.02)
            if resumed:
                assert not reflex_requests and not companion.focus_changes
        take = str(uuid.uuid4())
        started = time.perf_counter()
        result = await client.post(
            "/v1/desktop/voice/utterance",
            data={"session_id": sid, "request_id": take},
            files={"file": ("take.wav", audio.getvalue(), "audio/wav")},
        )
        admitted = time.perf_counter()
        assert result.status_code == 200, result.text
        admission = result.json()["result"]["admission"]
        assert admission["command_id"] == take
        if case == "resumed":
            assert admission["detail"] == SPOOL_RECEIPT_LIVE
            queued.set()
        else:
            assert admission["detail"] == (
                "steering queued" if case == "steer" else "prompt admitted"
            )
        assert len(transcript_times) == 1
        async with asyncio.timeout(60):
            ledger, acked = await take_ack
            while not ledger.receipts:
                if case == "missing_roster" and session._turn_bus().events("handoff"):
                    break
                if (
                    case != "missing_roster"
                    and reflex_requests
                    and utterance in reflex_requests[-1][1]
                ):
                    assert APP_MAIL in reflex_requests[-1][1], reflex_requests
                await asyncio.sleep(0.02)
            if resumed:
                # We can see the receipt before the independently scheduled
                # metadata hook has recorded the opening time.
                await turn_opened.wait()
        assert len(reflex_requests) == (2 if case == "steer" else 1)
        assert ledger.reflex_route == ("openrouter/fast" if resumed else "test/fast")
        foreground = (await host.status(session_id=sid)).frontmost_app_id
        if case == "missing_roster":
            # An admitted turn is not a switch. Unknown desktop facts require
            # a real handoff and an unchanged host, never a scripted success.
            assert APP_MAIL not in reflex_requests[-1][1]
            assert companion.wire("/apps") and not ledger.receipts
            [handoff] = session._turn_bus().events("handoff")
            assert handoff.payload["utterance"] == utterance
            assert handoff.payload["background_turn_active"]
            assert foreground == APP_NOTES and not companion.focus_changes
        elif case == "blocked":
            assert ledger.receipts[-1].status == "refused_safety", ledger.receipts
            assert (ledger.receipts[-1].error or "").startswith("policy_blocked:")
            assert foreground == APP_NOTES and not companion.focus_changes
        else:
            assert ledger.receipts[-1].status == "succeeded", ledger.receipts
            assert foreground == APP_MAIL
            [(target, landed)] = companion.focus_changes
            assert target == APP_MAIL
            if resumed:
                # Inspect only after dispatch: an extra resolver call before
                # the take would prewarm more than the desktop actually does.
                resolved = await asyncio.to_thread(session.resolve_model_tiers)
                assert [t.model_id for t in reflex_candidates(resolved)] == list(history)
                assert [t.model_id for t in resolved.mini_fallbacks] == ["fast"]
                assert opened_after_focus and landed <= opened_after_focus[0]
                if case == "resumed_pending":
                    # The in-flight turn must be cut before any slow answer.
                    await asyncio.wait_for(background_stopped.wait(), timeout=6)
                    [(purpose, began)] = background_calls
                    [returned] = focus_reply
                    assert purpose == "turn" and opened_after_focus[0] <= began <= returned
                else:
                    assert not background_started.is_set()
            print(
                f"{case} fixture session setup {setup_ms:.1f} ms, "
                f"upload to transcript {(transcript_times[0]-started)*1000:.1f} ms, "
                f"ACK {(acked-started)*1000:.1f} ms, "
                f"admission {(admitted-started)*1000:.1f} ms, "
                f"fast model {(reflex_requests[-1][0]-started)*1000:.1f} ms, "
                f"focus {(landed-started)*1000:.1f} ms"
            )
        # Let the brain finish only after observing the result, then verify
        # the negotiated HUD completion actually crossed the desktop stream.
        release_background.set()
        async with asyncio.timeout(60):
            while True:
                hud = [
                    frame["payload"]
                    for frame in frames
                    if frame.get("type") == "event"
                    and frame["payload"].get("turn_id") == ledger.turn_id
                    and frame["payload"].get("generation") == ledger.generation
                    and frame["payload"].get("type")
                    in {"computer_hud_display", "computer_turn_settled"}
                ]
                if hud and hud[-1]["type"] == "computer_turn_settled":
                    break
                await asyncio.sleep(0.02)
        assert hud[0]["state"] == "ack" and hud[0]["await_settlement"]
        assert hud[-1]["outcome"] == "complete", hud
        if case == "resumed":
            async with asyncio.timeout(10):
                while peek_inbox(directory):
                    await asyncio.sleep(0.02)
            assert len(reflex_requests) == 1
        if resumed:
            assert ledger.reflex_outcome == "skipped_s2"
            assert len(ledger.receipts) == 1
            assert len(background_calls) == (1 if case == "resumed_pending" else 0)
            assert [
                r["operation"] for r in companion.wire("/apps") if r["operation"] != "list"
            ] == ["focus"]
        assert len(companion.focus_changes) == (1 if resumed or case in ("idle", "steer") else 0)
        assert not companion.leases
    finally:
        queued.set()
        release_background.set()
        if inbox is not None:
            stop_inbox.set()
            await inbox
        if pump is not None:
            pump.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pump
        await client_cm.__aexit__(None, None, None)
        server.should_exit = True
        await asyncio.wait_for(serving, 30)
        listener.close()
        if runtime is not None:
            await runtime.aclose()
        if handle is not None:
            await handle.dispose()
        await host.aclose()
        companion.stop()
