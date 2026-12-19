"""The TUI's recovery hint wiring: ONE pipeline, two access patterns.

``OperatorApp._provider_recovery_hints`` is the shared front every surface of
the app routes a turn error through; its two thin twins differ ONLY in how the
Radient usage arm probes. ``_with_recovery_hint`` (sync, used by the
``on_turn_ended`` message handler) renders CACHE-ONLY and never blocks — a sync
handler runs on the app's event loop, and review round 1 (R1) measured its
previous inline probe freezing input/repaint for 5.04s — while
``_with_recovery_hint_async`` (used by the three worker sites) awaits the
bounded probe. These tests pin what both return for the cases the Radient
workstream added or could disturb: a Radient quota error gains the usage-limit
remedy on the awaited arm; the sync arm serves only what the process already
knows; a Radient AUTH error keeps its existing ``/login`` hint and does not
gain the quota one (no double-fire); and any other provider's quota error
stays byte-identical.

The store and the probe seams are injected — no test reads the operator's
credentials or the network — and the app object is built the same way
``test_usage_continuity`` builds it, without a running Textual app.

HOW "NEVER BLOCKS" IS ASSERTED. The sync arm's non-blocking claim used to be a
wall-clock ceiling (``elapsed < 0.5``). That ceiling was a proxy, and a loaded
runner crossed it: one CI head took 0.99 s to make the same call and failed a
test whose subject had not changed. The latency of a call that does no work is
the host's, not the product's, so the assertion now states the property that
makes the call non-blocking: the arm renders through the CACHE-ONLY producer and
never reaches the probing one, never runs a probe twin, and never sleeps. Those
are the only things on the path that could block, so catching them by identity
is stronger than any clock: a regression back to the inline probe fails here on
every machine, fast or loaded.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from local_operator.providers import radient_recovery as rr
from local_operator.providers.auth_store import AuthStore
from local_operator.tui.app import OperatorApp
from local_operator.tui.widgets.transcript import NoticeBlock

RENDERED_QUOTA = "out of credits (HTTP 402): insufficient credits"
RENDERED_AUTH = "authentication failed (HTTP 401): bad key"
SWITCH_HINT = "Switch models with /model."


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch: pytest.MonkeyPatch):
    """No test may read the operator's store or environment for a key."""
    import local_operator.providers.registry as registry

    monkeypatch.delenv("RADIENT_API_KEY", raising=False)
    monkeypatch.setattr(registry, "provider_secret_value", lambda *args, **kwargs: None)
    rr.reset_recovery_cache()
    yield
    rr.reset_recovery_cache()


def _app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, arm_probe: bool, calls: list[str]):
    """``OperatorApp`` with an injected store; probes record into ``calls``.

    Both probe seams are armed when ``arm_probe`` is set, and the SYNC one is a
    tripwire: the sync arm must never reach it (that is the R1 regression), so
    any call it records fails whichever test asserted a clean list.
    """
    import local_operator.providers.auth_store as auth_store_module

    store = AuthStore(tmp_path / "auth.db")
    if arm_probe:
        store.upsert_credential("radient", {"type": "oauth", "access": "tok-1", "refresh": "r"})

        async def probe_async(token: str):
            calls.append(token)
            return rr.parse_verification({"signup_grant": "pending", "grant_amount": 5})

        def probe_sync(token: str):
            calls.append(f"SYNC:{token}")
            return rr.parse_verification({"signup_grant": "pending", "grant_amount": 5})

        monkeypatch.setattr(rr, "_probe_verification_async", probe_async)
        monkeypatch.setattr(rr, "_probe_verification_sync", probe_sync)
    monkeypatch.setattr(auth_store_module, "shared_auth_store", lambda *args, **kwargs: store)

    app = OperatorApp(lambda: None)  # type: ignore[arg-type]
    app._session = MagicMock(model_label="radient/auto")
    return app


@pytest.mark.asyncio
async def test_the_awaited_arm_gains_the_usage_limit_remedy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    app = _app(monkeypatch, tmp_path, arm_probe=True, calls=calls)

    out = await app._with_recovery_hint_async(RENDERED_QUOTA)

    assert out.startswith(RENDERED_QUOTA)
    assert (
        f"\n{SWITCH_HINT} You haven't verified" in out
        and "Check your inbox" in out
        and "$5 in free credits" in out
    )
    assert len(out.splitlines()) <= 3
    assert "/login" not in out, "the quota remedy must not borrow the auth remedy"
    assert calls == ["tok-1"]


def _observed_sync_path(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record which recovery producer the sync arm chose, and forbid the slow ones.

    Why a spy rather than a clock: the sync arm is non-blocking BECAUSE it calls
    the cache-only producer, so that call is the property. Both producers are
    RECORDED (the probing one is legitimate for the awaited arm this test also
    exercises, so it cannot be a tripwire), the two network entry points raise,
    and the sync call's record is asserted before the awaited arm runs. These
    are attributes of ``radient_recovery`` alone, so holding them for the test's
    lifetime touches nothing outside that module.

    The probe TWINS are deliberately NOT patched: each test arms them itself (a
    recording tripwire in one, five-second sleepers in the other), and this
    helper must not silently replace an arm a test set up.

    ``time.sleep`` is NOT patched here: see :func:`_sync_call_without_sleep`.
    """
    from local_operator.providers import radient_recovery as rr

    seen: list[str] = []
    real_cached = rr.usage_limit_recovery_line_cached
    real_probing = rr.usage_limit_recovery_line

    def spy_cached(*, store=None):
        seen.append("cached")
        return real_cached(store=store)

    async def spy_probing(*args, **kwargs):
        seen.append("probing")
        return await real_probing(*args, **kwargs)

    def network_must_not_run(*_args, **_kwargs):
        raise AssertionError("the recovery arm reached the network — the sync arm is cache-only")

    monkeypatch.setattr(rr, "usage_limit_recovery_line_cached", spy_cached)
    monkeypatch.setattr(rr, "usage_limit_recovery_line", spy_probing)
    monkeypatch.setattr(rr, "fetch_me_verification_sync", network_must_not_run)
    monkeypatch.setattr(rr, "fetch_me_verification", network_must_not_run)
    return seen


def _sync_call_without_sleep(monkeypatch: pytest.MonkeyPatch, call: Callable[[], str]) -> str:
    """Run one synchronous arm call with ``time.sleep`` turned into a tripwire.

    ``rr.time`` IS the global ``time`` module, so this patch is process-wide:
    any thread in the worker that sleeps while it is in force raises too. It is
    therefore held only for the duration of ``call`` (``monkeypatch.context()``
    reverts it on exit), never across the awaited arm or the rest of the test.
    """

    def sleeping_must_not_run(*_args, **_kwargs):
        raise AssertionError("the sync arm slept — a sync handler must never block its loop")

    with monkeypatch.context() as scoped:
        scoped.setattr(time, "sleep", sleeping_must_not_run)
        return call()


@pytest.mark.asyncio
async def test_the_sync_arm_is_cache_only_and_never_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 1, R1: the sync path must not wait on a probe.

    Cold: the text renders unchanged with the CACHE producer reached and the
    probing producer untouched. Warm: the shared cache serves the sentence with
    no new probe.

    The non-blocking claim is asserted by provenance (see
    :func:`_observed_sync_path`), not by a wall clock — the property is which
    producer ran, and that is the same answer on a fast host and a loaded one.
    """
    calls: list[str] = []
    app = _app(monkeypatch, tmp_path, arm_probe=True, calls=calls)
    producers = _observed_sync_path(monkeypatch)

    cold = _sync_call_without_sleep(monkeypatch, lambda: app._with_recovery_hint(RENDERED_QUOTA))
    assert cold == f"{RENDERED_QUOTA}\n{SWITCH_HINT}"
    assert producers == ["cached"], (
        "the sync arm must render from the cache-only producer, exactly once — "
        f"reached {producers}"
    )
    assert calls == [], "the sync arm must not spend a probe"

    await app._with_recovery_hint_async(RENDERED_QUOTA)  # warms the shared cache

    warm = _sync_call_without_sleep(monkeypatch, lambda: app._with_recovery_hint(RENDERED_QUOTA))
    assert (
        f"\n{SWITCH_HINT} You haven't verified" in warm
        and "Check your inbox" in warm
        and "$5 in free credits" in warm
    )
    assert len(warm.splitlines()) <= 3
    assert calls == ["tok-1"], "the warm render must come from the cache"


def test_a_deliberately_slow_probe_does_not_delay_the_sync_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1's regression shape: arm probes that would burn five seconds and
    assert the sync arm never enters either of them.

    "Does not delay" is derived rather than timed: the only slow things on this
    path are the two probe twins, so proving neither was entered proves the arm
    cannot be delayed by them. The cache producer's call is recorded as positive
    evidence that the arm took the branch it is supposed to take.
    """
    calls: list[str] = []
    app = _app(monkeypatch, tmp_path, arm_probe=False, calls=calls)
    store = AuthStore(tmp_path / "slow.db")
    store.upsert_credential("radient", {"type": "oauth", "access": "tok-1", "refresh": "r"})

    def slow_sync(token: str):
        calls.append(f"SYNC:{token}")
        time.sleep(5)
        return None

    async def slow_async(token: str):
        calls.append(token)
        await asyncio.sleep(5)
        return None

    monkeypatch.setattr(rr, "_probe_verification_sync", slow_sync)
    monkeypatch.setattr(rr, "_probe_verification_async", slow_async)
    import local_operator.providers.auth_store as auth_store_module

    monkeypatch.setattr(auth_store_module, "shared_auth_store", lambda *a, **k: store)
    rr.reset_recovery_cache()
    producers = _observed_sync_path(monkeypatch)

    out = _sync_call_without_sleep(monkeypatch, lambda: app._with_recovery_hint(RENDERED_QUOTA))

    assert out == f"{RENDERED_QUOTA}\n{SWITCH_HINT}"
    assert producers == ["cached"], f"the sync arm reached {producers}, not the cache"
    assert calls == [], "neither probe twin may run on the sync path"


def test_the_sync_arm_answers_the_no_credential_case_without_a_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    app = _app(monkeypatch, tmp_path, arm_probe=False, calls=calls)

    out = app._with_recovery_hint(RENDERED_QUOTA)

    assert out == f"{RENDERED_QUOTA}\n{SWITCH_HINT} {rr._neutral_text()}"
    assert len(out.splitlines()) <= 3
    assert calls == []


@pytest.mark.asyncio
async def test_a_radient_auth_error_keeps_its_login_hint_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The disjointness the display sites depend on: auth hint + switch hint, no quota probe."""
    calls: list[str] = []
    app = _app(monkeypatch, tmp_path, arm_probe=True, calls=calls)

    out = app._with_recovery_hint(RENDERED_AUTH)
    awaited = await app._with_recovery_hint_async(RENDERED_AUTH)

    assert "/login radient" in out and "/login radient" in awaited
    assert out.endswith(f"\n{SWITCH_HINT}") and awaited.endswith(f"\n{SWITCH_HINT}")
    assert len(out.splitlines()) == 3 and len(awaited.splitlines()) == 3
    assert "Check your inbox" not in out and "Check your inbox" not in awaited
    assert calls == [], "an auth error must not spend a Radient usage probe"


@pytest.mark.asyncio
async def test_another_providers_quota_error_is_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    app = _app(monkeypatch, tmp_path, arm_probe=True, calls=calls)
    app._session = MagicMock(model_label="openai/gpt-5")

    expected = f"{RENDERED_QUOTA}\n{SWITCH_HINT}"
    assert app._with_recovery_hint(RENDERED_QUOTA) == expected
    assert await app._with_recovery_hint_async(RENDERED_QUOTA) == expected
    assert calls == []


@pytest.mark.asyncio
async def test_the_notice_gains_the_sentence_when_the_probe_lands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker half: the settled notice is EXTENDED in place, not replaced."""
    calls: list[str] = []
    app = _app(monkeypatch, tmp_path, arm_probe=True, calls=calls)
    notice = NoticeBlock(RENDERED_QUOTA, "error")

    await app._finish_recovery_notice(notice, RENDERED_QUOTA)

    text = notice.text()
    assert text.startswith(RENDERED_QUOTA)
    assert "Check your inbox" in text and "$5 in free credits" in text
    assert calls == ["tok-1"]


@pytest.mark.asyncio
async def test_the_scheduler_kicks_only_when_a_probe_could_decide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_schedule_recovery_notice``'s gate, and its worker wiring, in one pass."""
    calls: list[str] = []
    app = _app(monkeypatch, tmp_path, arm_probe=True, calls=calls)
    tasks: list[asyncio.Task[None]] = []

    def fake_run_worker(coro, **kwargs):  # noqa: ANN001 — Textual's shape
        assert kwargs.get("thread") is False
        tasks.append(asyncio.create_task(coro))
        return MagicMock()

    app.run_worker = fake_run_worker  # type: ignore[method-assign]
    notice = NoticeBlock(RENDERED_QUOTA, "error")

    # Cold: a probe could decide, so a worker is scheduled — and its completion
    # extends the notice.
    app._schedule_recovery_notice(notice, RENDERED_QUOTA)
    assert len(tasks) == 1
    await tasks[0]
    assert "Check your inbox" in notice.text()

    # Warm cache, non-quota error, non-Radient provider: nothing more scheduled.
    app._schedule_recovery_notice(notice, RENDERED_QUOTA)
    app._schedule_recovery_notice(notice, RENDERED_AUTH)
    app._session = MagicMock(model_label="openai/gpt-5")
    app._schedule_recovery_notice(notice, RENDERED_QUOTA)
    assert len(tasks) == 1


# ---------------------------------------------------------------------------
# Slice B: Switch Model CTA composition, inclusion/exclusion, and accent
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error_text",
    [
        "rate limit or quota exceeded (HTTP 429): too many requests",
        "out of credits (HTTP 402): balance is zero",
        "provider timeout: upstream did not respond",
        "transient provider error (HTTP 503): overloaded",
        "provider error (HTTP 502): bad gateway",
        "Failover exhausted for 'anthropic/claude-opus-4-6' after trying 2 target(s)",
        "No API key configured for provider 'anthropic'.",
        "failed on anthropic/claude-opus-4-6: rate limit or quota exceeded (HTTP 429): try later",
    ],
)
def test_switch_hint_appended_to_switchable_provider_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_text: str
) -> None:
    app = _app(monkeypatch, tmp_path, arm_probe=False, calls=[])
    app._session = MagicMock(model_label="anthropic/claude-opus-4-6")

    out = app._with_recovery_hint(error_text)
    assert out == f"{error_text}\n{SWITCH_HINT}"
    assert len(out.splitlines()) == 2
    assert ".." not in out
    assert app._has_provider_switch_hint(out) is True
    # Idempotency: calling twice never duplicates the switch hint.
    assert app._with_recovery_hint(out) == out


@pytest.mark.parametrize(
    "error_text,kwargs",
    [
        ("aborted", {"aborted": True}),
        ("rate limit or quota exceeded (HTTP 429): cancelled", {"aborted": True}),
        ("runtime retired during turn", {"cut_off": True}),
        ("invalid request (HTTP 400): bad schema", {}),
        ("MCP server 'linear' authentication failed: 401 unauthorized", {}),
        ("context length exceeded: prompt too long (200000 tokens)", {}),
        ("content filter triggered by safety policy", {}),
        ("provider error: unknown internal exception", {}),
        ("unexpected local tool failure", {}),
    ],
)
def test_switch_hint_excluded_for_non_switchable_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_text: str,
    kwargs: dict[str, object],
) -> None:
    app = _app(monkeypatch, tmp_path, arm_probe=False, calls=[])
    app._session = MagicMock(model_label="anthropic/claude-opus-4-6")

    out = app._with_recovery_hint(error_text, **kwargs)  # type: ignore[arg-type]
    assert SWITCH_HINT not in out
    assert app._has_provider_switch_hint(out) is False


def test_switch_hint_uses_structured_provider_failure_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.harness.types import ProviderFailure

    app = _app(monkeypatch, tmp_path, arm_probe=False, calls=[])
    app._session = MagicMock(model_label="anthropic/claude-opus-4-6")

    switchable = ProviderFailure(
        provider="anthropic",
        model_id="claude-opus-4-6",
        kind="unknown",
        failover_state="none_configured",
    )
    out = app._with_recovery_hint("custom upstream refusal", provider_failure=switchable)
    assert out == f"custom upstream refusal\n{SWITCH_HINT}"

    non_switchable = ProviderFailure(
        provider="anthropic",
        model_id="claude-opus-4-6",
        kind="request",
        failover_state="none_configured",
    )
    out_req = app._with_recovery_hint("custom upstream refusal", provider_failure=non_switchable)
    assert out_req == "custom upstream refusal"


@pytest.mark.asyncio
async def test_cold_radient_402_folds_delayed_guidance_onto_switch_hint_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cold sync render adds line 2 switch hint; delayed probe folds onto line 2 (<= 3 lines)."""
    from local_operator.tui.widgets.transcript import NoticeBlock

    calls: list[str] = []
    app = _app(monkeypatch, tmp_path, arm_probe=True, calls=calls)
    tasks: list[object] = []
    app.run_worker = lambda coro, **_kw: tasks.append(coro)  # type: ignore[method-assign]

    rendered = app._with_recovery_hint(RENDERED_QUOTA)
    assert rendered == f"{RENDERED_QUOTA}\n{SWITCH_HINT}"
    notice = NoticeBlock(rendered, "error", accent="/model")
    app._schedule_recovery_notice(notice, RENDERED_QUOTA)
    assert len(tasks) == 1
    await tasks[0]  # type: ignore[misc]
    final_text = notice.text()
    assert final_text.startswith(f"{RENDERED_QUOTA}\n{SWITCH_HINT} ")
    assert "Check your inbox" in final_text
    assert len(final_text.splitlines()) <= 3
    assert ".." not in final_text
    assert notice._accent == "/model"


@pytest.mark.asyncio
async def test_cold_radient_402_restate_never_injects_switch_hint_when_excluded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 Major #4: cold-cache Radient 402 restate must preserve exclusions
    (``switch_model_suggested=False``, ``cut_off=True``, ``aborted=True``) and
    keep ``accent=""`` with zero ``/model`` injection.
    """
    calls: list[str] = []
    app = _app(monkeypatch, tmp_path, arm_probe=True, calls=calls)
    tasks: list[object] = []
    app.run_worker = lambda coro, **_kw: tasks.append(coro)  # type: ignore[method-assign]

    # 1. Explicit switch_model_suggested=False via provider_failure metadata.
    excluded_pf = {
        "provider": "radient",
        "model_id": "auto",
        "kind": "billing",
        "switch_model_suggested": False,
    }
    rendered = app._with_recovery_hint(RENDERED_QUOTA, provider_failure=excluded_pf)
    assert SWITCH_HINT not in rendered
    notice = NoticeBlock(rendered, "error", accent="")
    app._schedule_recovery_notice(
        notice,
        RENDERED_QUOTA,
        allow_switch_hint=False,
        provider_failure=excluded_pf,
    )
    assert len(tasks) == 1
    await tasks[0]  # type: ignore[misc]
    assert SWITCH_HINT not in notice.text()
    assert "Check your inbox" in notice.text()
    assert notice._accent == ""

    # Even a direct call to _finish_recovery_notice without allow_switch_hint
    # must not re-classify bare text into injecting Switch models with /model.
    rr.reset_recovery_cache()
    notice_direct = NoticeBlock(rendered, "error", accent="")
    await app._finish_recovery_notice(notice_direct, rendered)
    assert SWITCH_HINT not in notice_direct.text()
    assert "Check your inbox" in notice_direct.text()
    assert notice_direct._accent == ""

    # 2. cut_off=True and aborted=True: _schedule_recovery_notice skips probing
    #    completely, and direct _finish_recovery_notice also keeps exclusions.
    rr.reset_recovery_cache()
    tasks.clear()
    cut_rendered = app._with_recovery_hint(RENDERED_QUOTA, cut_off=True)
    assert SWITCH_HINT not in cut_rendered
    cut_notice = NoticeBlock(cut_rendered, "error", accent="")
    app._schedule_recovery_notice(cut_notice, RENDERED_QUOTA, cut_off=True)
    app._schedule_recovery_notice(cut_notice, RENDERED_QUOTA, aborted=True)
    assert len(tasks) == 0
    await app._finish_recovery_notice(cut_notice, cut_rendered)
    assert SWITCH_HINT not in cut_notice.text()
    assert cut_notice._accent == ""


def test_notice_block_receives_slash_model_accent_for_switch_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify real NoticeBlock renders with accent='/model' when hint is present."""
    from local_operator.tui.widgets.transcript import NoticeBlock

    app = _app(monkeypatch, tmp_path, arm_probe=False, calls=[])
    app._session = MagicMock(model_label="anthropic/claude-opus-4-6")

    rendered = app._with_recovery_hint("rate limit or quota exceeded (HTTP 429): busy")
    accent = "/model" if app._has_provider_switch_hint(rendered) else ""
    assert accent == "/model"
    block = NoticeBlock(rendered, "error", accent=accent)
    assert block._accent == "/model"
    assert "/model" in block.text()
