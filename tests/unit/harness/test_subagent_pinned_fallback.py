"""A pinned child moved off its model must SAY SO — on the row and on the stream.

The pin exists so a delegated review cannot collapse onto the author's model
(``Session._launch_subagent``: "Independence that can silently collapse into
self-review is not independence"). Before this change a provider fallback did
exactly that collapse SILENTLY: the relay overwrote the job's ``model_label``
with the effective model, the pin label survived nowhere, and the band, the
dock and the parent's ``wait`` receipt all reported the substitute with no sign
anyone had asked for something else.

The writer under test is the relay's ``ModelChangeEvent`` branch
(``harness/subagent.py``), and each surface is pinned by its own test:

* the JOB ROW keeps the requested label forever and carries the fallback
  marker + reason while the substitution stands (and clears them on recovery);
* the PARENT STREAM gets one notice per fallback episode with all four facts —
  the two models in the product's vocabulary, joined as an atomic `A → B` pair;
* the ROSTER ROW (the sidecar projection) carries the pin label so a restored
  row still renders the badge after a restart;
* ``wait``'s ``_job_summary`` names both models;
* the band's model segment renders the badge — the full pair while the row can
  hold it, the shed `⚠ <effective>` form below that, and the same suffix on the
  irreducible rung — because the pair must never evict cwd or the context
  reading the base row kept (D1/U2);
* the DURABLE COMPLETION row states the pin — the surface the walk-away flow
  ends on, which no replay of the live notice reaches (U1);
* the mobile projection carries the badge AND its boolean, so the phone's
  roster row can paint the substitution without parsing prose.

The NEGATIVE ARM is as load-bearing as the positive one: a child with no pin
(``owns_model`` False/None — every reviewer/qa-tester/coder launched without an
effort tier) must never get the marker, the notice, or the badge. Those roles
are SUPPOSED to inherit the parent, and a fix that marked every child would
pass a test that only asserted "a marker appears".
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, cast

import pytest
from textual.widgets import Static

from local_operator.harness.jobs import (
    AsyncJob,
    AsyncJobManager,
    is_model_fallback,
    model_fallback_badge,
)
from local_operator.harness.subagent import _make_relay
from local_operator.harness.types import (
    AbortSignal,
    AgentEvent,
    ChatRequest,
    ModelChangeEvent,
    ModelSpec,
    NoticeEvent,
    StreamEndEvent,
    StreamEvent,
)
from local_operator.providers.auth_store import AuthStore, OAuthAccess
from local_operator.tui.widgets.subagent_panel import job_stats

#: The incident's shape: a role-pinned review child (``effort:hi`` through
#: ``subagents.models.hi``) and the operator's own session model — which is
#: what their fallback chain reaches first.
PIN = "anthropic/claude-sonnet-5-5"
EFFECTIVE = "deepseek/deepseek-flash"


def _pinned_job() -> SimpleNamespace:
    """One duck-typed job row in the pinned state, exactly as registration + a
    route edge leave it: ``owns_model`` and ``requested_model_label`` stamped,
    ``model_label`` on the effective model."""
    return SimpleNamespace(
        id="designer1",
        type="task",
        label="round1-designer",
        agent_role="designer",
        trajectory=[],
        owns_model=True,
        requested_model_label=PIN,
        model_label=PIN,
        model_fallback=False,
        model_fallback_reason="",
        # The effort half of the same registration stamp, and the level the
        # fallback is actually running at while one stands. Both default to the
        # unrecorded ``None``, which is what a child that asked for no level
        # carries; the effort tests set them.
        requested_effort=None,
        model_fallback_effort=None,
    )


def _relay(job: Any, emitted: list[Any]) -> Any:
    async def _emit(event: Any) -> None:
        emitted.append(event)

    return _make_relay(
        str(job.id),
        str(job.label),
        job,
        AsyncJobManager(),
        _emit,
        lambda _progress: None,
        {"text": "", "error": None},
    )


def _fallback_event(
    reason: str = "provider failure", *, effort: str | None = None
) -> ModelChangeEvent:
    """A descent edge; ``effort`` is the level the TARGET will run at, which is
    ``None`` for a model with no effort knob (``failover.spec_for_target``)."""
    return ModelChangeEvent(
        provider="deepseek",
        model_id="deepseek-flash",
        reason=reason,
        is_fallback=True,
        effort=effort,
        context_window=160_000,
    )


def _recovery_event() -> ModelChangeEvent:
    return ModelChangeEvent(
        provider="anthropic",
        model_id="claude-sonnet-5-5",
        reason="primary model recovered",
        is_fallback=False,
    )


# ---------------------------------------------------------------------------
# the job row: marker, reason, and the pin that is never overwritten
# ---------------------------------------------------------------------------


def test_a_fallback_edge_marks_the_pinned_job_and_keeps_the_pin() -> None:
    """(a) The effective label moves; the requested label does NOT.

    Without the split, ``model_label`` following the fallback ERASES the only
    record of what was asked for — the state this whole surface exists to
    render.
    """
    job = _pinned_job()
    emitted: list[Any] = []
    asyncio.run(_relay(job, emitted)(_fallback_event()))

    assert job.model_fallback is True
    assert job.model_fallback_reason == "provider failure"
    assert job.requested_model_label == PIN
    assert job.model_label == EFFECTIVE
    assert model_fallback_badge(job.requested_model_label, job.model_label) == (
        f"{PIN} → DeepSeek V4.1 Flash ⚠ fallback"
    )


def test_a_recovery_edge_clears_the_marker_and_its_reason() -> None:
    """(b) A badge that outlived the fallback would claim a substitution that
    has ended — the same class of lie as the silent one, in reverse."""
    job = _pinned_job()
    relay = _relay(job, [])
    asyncio.run(relay(_fallback_event()))
    assert job.model_fallback is True

    asyncio.run(relay(_recovery_event()))
    assert job.model_fallback is False
    assert job.model_fallback_reason == ""
    assert job.model_label == PIN
    assert model_fallback_badge(job.requested_model_label, job.model_label) == ""


def test_an_unpinned_child_is_never_marked_and_never_notices() -> None:
    """(c) The negative control: inherit-by-design children stay untouched.

    A plain ``task`` child (no effort tier, no role pin) passes
    ``model_spec=None`` and ``owns_model`` stays False; the effective label is
    still kept current — that was always the relay's job — but none of the
    pin-integrity state may fire.
    """
    job = _pinned_job()
    job.owns_model = False
    job.requested_model_label = None
    emitted: list[Any] = []
    asyncio.run(_relay(job, emitted)(_fallback_event()))

    assert job.model_fallback is False
    assert job.model_fallback_reason == ""
    assert job.model_label == EFFECTIVE  # the label tracking still works
    assert [e for e in emitted if isinstance(e, NoticeEvent)] == []


def test_a_fallback_that_lands_on_the_pin_does_not_mark_the_job() -> None:
    """A route edge reporting the PIN as the effective model is not a
    substitution — nothing to mark, nothing to say."""
    job = _pinned_job()
    emitted: list[Any] = []
    event = _fallback_event()
    event.provider, event.model_id = "anthropic", "claude-sonnet-5-5"
    asyncio.run(_relay(job, emitted)(event))

    assert job.model_fallback is False
    assert [e for e in emitted if isinstance(e, NoticeEvent)] == []


# ---------------------------------------------------------------------------
# the parent-stream notice
# ---------------------------------------------------------------------------


def test_the_notice_carries_the_four_facts() -> None:
    """(d) The operator-visible sentence: WHICH child (label + role), the pin,
    the effective model, and the route edge's own cause.

    The enriched cause ("anthropic refused (rate limit)") is what the failover
    driver will hand the event once the mechanism names the refusing provider;
    this test fakes that input because the notice's contract is pass-through —
    it must carry the phrase VERBATIM and never re-derive or invent one.
    """
    job = _pinned_job()
    emitted: list[Any] = []
    asyncio.run(_relay(job, emitted)(_fallback_event(reason="anthropic refused (rate limit)")))

    notices = [e for e in emitted if isinstance(e, NoticeEvent)]
    assert len(notices) == 1
    notice = notices[0]
    assert notice.kind == "warning"
    text = notice.text
    assert "round1-designer" in text  # the child's label
    assert "(designer)" in text  # its role, spelled as the role clause
    # The two models in the product's own vocabulary (UX U3), joined as an
    # `A → B` pair — the same relation spelling the band's badge uses (D4).
    assert "Claude Sonnet 5.5 → DeepSeek V4.1 Flash" in text.replace("\u00a0", " ")
    # And the pair is ONE wrap token: `wrap_cells` splits on ASCII spaces
    # only, so it can never be broken between requested and effective.
    from local_operator.tui.widgets.transcript import wrap_cells

    assert "\u00a0→\u00a0" in text
    for width in (110, 74, 60):
        rows = wrap_cells(text, width)
        assert any(
            "Claude\u00a0Sonnet\u00a05.5\u00a0→\u00a0DeepSeek\u00a0V4.1\u00a0Flash" in row
            for row in rows
        ), (width, rows)
    assert "anthropic" in text and "rate limit" in text  # the refusing cause
    # The toast glance names the child and the target rather than slicing prose.
    assert "round1-designer" in notice.headline
    assert EFFECTIVE in notice.headline

    # And today's un-enriched reason is carried just as faithfully — the
    # sentence loses detail, never truth.
    plain_job = _pinned_job()
    plain_emitted: list[Any] = []
    asyncio.run(_relay(plain_job, plain_emitted)(_fallback_event()))
    [plain] = [e for e in plain_emitted if isinstance(e, NoticeEvent)]
    assert "provider failure" in plain.text


def test_one_notice_per_fallback_episode() -> None:
    """A later hop to another fallback updates the row without re-announcing
    the descent; a genuine recovery clears the marker so the NEXT episode
    speaks again — dedup on the transition, not on the event count."""
    job = _pinned_job()
    emitted: list[Any] = []
    relay = _relay(job, emitted)

    asyncio.run(relay(_fallback_event()))
    asyncio.run(relay(_fallback_event()))
    assert len([e for e in emitted if isinstance(e, NoticeEvent)]) == 1

    asyncio.run(relay(_recovery_event()))
    asyncio.run(relay(_fallback_event()))
    notices = [e for e in emitted if isinstance(e, NoticeEvent)]
    assert len(notices) == 2, "a new episode after a recovery is news again"
    assert job.model_fallback is True


@pytest.mark.asyncio
@pytest.mark.parametrize("first_model", ["claude-test-sibling", "claude-sonnet-5-5"])
@pytest.mark.parametrize("keyless", [False, True], ids=["keyed", "keyless"])
async def test_the_first_vendor_crossing_is_live_after_a_family_notice(
    tmp_path, first_model: str, keyless: bool
) -> None:
    from local_operator.providers.failover import (
        FailoverRouteState,
        FallbackTarget,
        ProviderError,
        parse_selector,
        stream_with_failover,
    )
    from tests.unit.providers.test_failover import FakeAuth
    from tests.unit.session.test_pinned_subagent_model import make_session

    parent = make_session(tmp_path)
    job = _effort_pinned_job()
    notices: list[NoticeEvent] = []
    at_dispatch: list[tuple[str, int]] = []
    route = FailoverRouteState(launch_pin=PIN)
    family = f"openrouter/anthropic/{first_model}"
    crossing = "ollama/fixture-local" if keyless else "openai/gpt-5.4"
    later = "zai/glm-5.3"
    request = ChatRequest(model=ModelSpec(provider="anthropic", model_id="claude-sonnet-5-5"))
    abort: AbortSignal | None = None

    class Auth(FakeAuth):
        async def get_api_key(
            self, provider: str, session_id: str | None = None, **kwargs: Any
        ) -> str | None:
            key = await super().get_api_key(provider, session_id, **kwargs)
            if abort is not None and provider == crossing.split("/", 1)[0]:
                abort.abort("fixture aborted before adapter dispatch")
            return key

    auth = Auth({p: ["fixture"] for p in ("openrouter", "openai", "zai")})

    async def observe(event: AgentEvent) -> None:
        if isinstance(event, NoticeEvent):
            notices.append(event)

    # Older relay builds have no dispatch hook. Still run the complete walk
    # on that baseline, so red is the missing live notice, not a signature error.
    kwargs: dict[str, Any] = {}
    if hasattr(route, "on_fallback_dispatch"):
        kwargs["bind_fallback_dispatch"] = lambda callback: setattr(
            route, "on_fallback_dispatch", callback
        )
    unsubscribe = parent.subscribe(observe)
    relay = _make_relay(
        job.id,
        job.label,
        job,
        parent.jobs,
        parent._emit,
        lambda _: None,
        {"text": "", "error": None},
        **kwargs,
    )

    async def settle(target: FallbackTarget | None, reason: str) -> None:
        if target is None:
            await relay(_recovery_event())
        else:
            provider, model_id = parse_selector(target.selector)
            await relay(
                ModelChangeEvent(
                    provider=provider,
                    model_id=model_id,
                    effort=target.effort,
                    reason=reason,
                    is_fallback=True,
                )
            )

    route.on_settle = settle

    class Client:
        async def stream(
            self, request: ChatRequest, api_key: str | None, oauth_access: OAuthAccess | None = None
        ) -> AsyncIterator[StreamEvent]:
            selector = f"{request.model.provider}/{request.model.model_id}"
            assert selector in (family, crossing, later), "a required-key miss must not dispatch"
            if selector == crossing and keyless:
                assert api_key is None and oauth_access is None
            else:
                assert api_key or oauth_access
            at_dispatch.append((selector, len(notices)))
            if selector == family:
                raise ProviderError(503, "fixture sibling offline", retryable=False)
            yield StreamEndEvent(stop_reason="stop")

    async def walk(req: ChatRequest, chain: list[Any]) -> None:
        async for _ in stream_with_failover(
            req,
            auth,
            {"retry": {"maxRetries": 0, "fallbackChains": {"default": chain}}},
            lambda _spec: Client(),
            route_state=route,
            signal=abort,
        ):
            pass

    cross_hop = (
        crossing if keyless else {"provider": "openai", "model": "gpt-5.4", "effort": "medium"}
    )
    chain = [family, "google/gemini-3-pro", cross_hop, later]
    try:
        # An aggregator sibling or same-model alias is in the pin's family.
        await route.activate(FallbackTarget(family), "ordinary first descent")
        assert len(notices) == 1 and family in notices[0].headline

        # The helper walks a credential miss and does dispatch cross-vendor,
        # but cannot own the child's first *turn* notice.
        await walk(request.model_copy(update={"purpose": "aside"}), chain)
        assert at_dispatch[-1] == (crossing, 1)
        assert len(notices) == 1

        await walk(request, chain)
        assert len(notices) == 2
        assert at_dispatch[-1] == (crossing, 2)  # parent's fan-out before output or completion
        assert crossing in notices[1].headline
        if not keyless:
            assert "effort xhigh → medium" in notices[1].text
        assert "HTTP 503" in notices[1].text

        await walk(request, chain)
        await route.activate(FallbackTarget(later), "not the first crossing")
        await walk(request, chain)
        await relay(_recovery_event().model_copy(update={"context_metadata": True}))
        await walk(request, chain)
        assert len(notices) == 2

        await route.clear_settled("fixture primary served")
        route.clear_target(FallbackTarget("google/gemini-3-pro"))
        direct = ["google/gemini-3-pro", cross_hop]
        await walk(request.model_copy(update={"purpose": "aside"}), direct)
        # The direct helper warns before an eligible hop, not for the previous
        # missing-required-key hop. The turn won't repeat it.
        assert len(notices) == 3
        assert crossing in notices[2].headline
        assert at_dispatch[-1] == (crossing, 3)
        await walk(request, direct)
        assert len(notices) == 3
        assert at_dispatch[-1] == (crossing, 3)

        await route.clear_settled("fixture primary served")
        abort = AbortSignal()
        before = len(at_dispatch)
        with pytest.raises(ProviderError, match="fixture aborted before adapter dispatch"):
            await walk(request, [cross_hop])
        assert len(notices) == 3 and len(at_dispatch) == before
    finally:
        unsubscribe()
        await parent.dispose()


@pytest.mark.asyncio
async def test_real_child_build_binds_its_own_strict_receipt(tmp_path, monkeypatch) -> None:
    from local_operator.harness.subagent import _build_child_session
    from local_operator.model.configure import SessionStreamFn, create_stream_fn
    from local_operator.session.credential_binding import CredentialBinding, record
    from tests.unit.session.test_pinned_subagent_model import make_session

    config_dir = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    parent = make_session(tmp_path)
    auth = AuthStore(tmp_path / "auth.db", config_dir=config_dir)
    stream = create_stream_fn(auth, {}, session_id=parent.session_id)
    monkeypatch.setattr(parent, "_stream_fn", stream)
    try:
        await record(parent._transcript, CredentialBinding("anthropic", "parent-owner", 1))
        child = await _build_child_session(
            label="pinned",
            prompt="fixture",
            parent_session=parent,
            model_spec=ModelSpec(provider="anthropic", model_id="claude-sonnet-5-5"),
            job_id="fixture-child",
            resume_dir=tmp_path / "fixture-child",
        )
        try:
            assert isinstance(child._stream_fn, SessionStreamFn)
            read = child._stream_fn._route_state.pinned_binding_reader
            assert read is not None and stream._route_state.pinned_binding_reader is None
            assert read(child.session_id, "anthropic") is None
            await record(child._transcript, CredentialBinding("anthropic", "child-owner", 2))
            receipt = read(child.session_id, "anthropic")
            assert receipt is not None and receipt[0] == "child-owner"
            with pytest.raises(ValueError, match="requesting transcript"):
                read(parent.session_id, "anthropic")
        finally:
            await child.dispose()
    finally:
        await parent.dispose()
        await stream.close()
        auth.close()


def test_the_notice_builder_states_the_role_only_when_recorded() -> None:
    """A duck row without a role still gets a grammatical sentence."""
    from local_operator.harness.subagent import _pinned_fallback_notice

    text = _pinned_fallback_notice("a", "", PIN, EFFECTIVE, "cause")
    assert text == (
        "subagent 'a' pinned Claude\u00a0Sonnet\u00a05.5\u00a0→\u00a0"
        "DeepSeek\u00a0V4.1\u00a0Flash — cause."
    )


# ---------------------------------------------------------------------------
# the roster round trip (the row that survives a restart)
# ---------------------------------------------------------------------------


def test_the_pin_label_survives_the_roster_round_trip() -> None:
    """(f) A restored row has labels but no runtime flag; the badge must still
    render from the comparison, which is why ``requested_model_label`` is a
    persisted field — and why the flag/reason pair deliberately is not (a
    strict reader that meets an unknown key drops the whole row)."""
    from local_operator.session.session import _subagent_job_row

    job = AsyncJob(
        start_time=0,
        id="designer1",
        type="task",
        label="round1-designer",
        model_label=EFFECTIVE,
        requested_model_label=PIN,
        owns_model=True,
        model_fallback=True,
        model_fallback_reason="provider failure",
    )
    row = _subagent_job_row(job)
    assert row["requested_model_label"] == PIN
    assert "model_fallback" not in row
    assert "model_fallback_reason" not in row

    restored = AsyncJob.model_validate(row)
    assert restored.requested_model_label == PIN
    assert restored.model_label == EFFECTIVE
    assert restored.model_fallback is False  # the reason is what a restart loses
    assert model_fallback_badge(restored.requested_model_label, restored.model_label) != ""


# ---------------------------------------------------------------------------
# the badge renderer and the surfaces that paint it
# ---------------------------------------------------------------------------


def test_the_badge_renders_only_while_the_pin_is_off() -> None:
    """One rule, three spellings: the full pair, the effective half only when
    the row cannot hold the pair, and nothing at all while the pin serves."""
    assert model_fallback_badge(PIN, EFFECTIVE) == f"{PIN} → DeepSeek V4.1 Flash ⚠ fallback"
    # Serving the pin, no pin, or nothing to compare: no badge.
    assert model_fallback_badge(PIN, PIN) == ""
    assert model_fallback_badge(None, EFFECTIVE) == ""
    assert model_fallback_badge(PIN, None) == ""
    assert model_fallback_badge("", "") == ""
    # The SAME predicate every pin-integrity surface keys on (the dock's
    # marker, the projection's boolean, the completion row's clause):
    # divergence of the two labels, never the runtime-only flag.
    assert is_model_fallback(PIN, EFFECTIVE) is True
    assert is_model_fallback(PIN, PIN) is False
    assert is_model_fallback(None, EFFECTIVE) is False
    assert is_model_fallback("", "") is False
    # Naming's honesty rule bounds the effective half: an unresolvable model
    # keeps its selector rather than acquiring a fictional name.
    assert model_fallback_badge("a/x", "unknown/vendor-model") == (
        "a/x → unknown/vendor-model ⚠ fallback"
    )


def test_the_band_paints_the_badge_for_a_pinned_child_off_its_model() -> None:
    """The TUI surface ``job_stats``' model reaches: while the child's page is
    open the band must show the substitution instead of the bare effective
    name — in the form the width can afford, never at the expense of the
    ordinary readings (design D1 / UX U2: at 80x24 the 64-cell pair used to
    take cwd and the context reading with it, leaving the band LESS
    informative than the base row it replaced).
    """
    from local_operator.tui.widgets.status_line import StatusLine, SubagentBand
    from tests.unit.tui.test_subagent_stats import _Dock

    status = StatusLine(cast(Static, _Dock(150)))
    status.update(
        model_label=EFFECTIVE, context_tokens=1, context_window=10, cwd="/Users/tester/wt"
    )
    status.set_subagent(
        SubagentBand(
            model_label=EFFECTIVE,
            requested_model_label=PIN,
            label="round1-designer",
            context_tokens=44_000,
            context_window=160_000,
            cost="$0.041",
            effort="hi",
        )
    )

    # Wide: the full pair, with the EFFECTIVE half resolved to its display
    # name (D5) while the requested half stays the pin's recorded selector.
    wide = status.render_text(150).plain
    assert f"{PIN} → DeepSeek V4.1 Flash ⚠ fallback" in wide, wide

    # At 76 cells, the full versioned name no longer fits the effective
    # half. The existing compact rung uses the ID while preserving worktree
    # and context, rather than hiding either to fit the longer label.
    narrow = status.render_text(76).plain
    assert "⚠ deepseek-flash" in narrow, narrow
    assert "→" not in narrow, narrow
    assert "⌂ wt" in narrow, narrow
    assert "27.5%/160k" in narrow, narrow

    # Below the ladder the irreducible rung carries the same marker under the
    # child's name — the design round's proposed shape.
    tiny = status.render_text(30).plain
    assert "⚠ deepseek-flash" in tiny, tiny
    assert "round1-des" in tiny, tiny

    # The ⚠ takes the app's `warning` semantic as an ADDITIVE cue (D3): the
    # text cues (→, ⚠, fallback) do not move, and NO_COLOR loses none of them.
    from local_operator.tui import theme as theme_mod

    ink = {
        wide[span.start : span.end].strip(): getattr(span.style, "color", None)
        for span in status.render_text(150).spans
    }
    marker_ink = ink.get("⚠")
    assert marker_ink is not None
    assert marker_ink.name == theme_mod.semantic_color("warning")

    # The negative arm: a child on its pin paints the resolved display name as
    # before, and a consumer that carries no pin (every band built before this
    # field existed) is unaffected.
    status.set_subagent(SubagentBand(model_label=PIN, requested_model_label=PIN))
    on_pin = status.render_text(150).plain
    assert "⚠" not in on_pin, on_pin


def test_the_completion_row_states_the_pin_the_walk_away_reader_needs() -> None:
    """UX round 1, U1: the walk-away flow ends on the completion delivery.

    The transcript notice is a LIVE row — it scrolls and no replay carries
    it — and the roster distinguishes a completed pinned-fallback child only
    via the dock marker, so the durable row itself must say the pin was
    abandoned. Selectors, because this row is handed to the MODEL as well as
    shown, and the ``wait`` receipt beside it speaks the same spelling; the
    route edge's cause rides along when the live row still carries one.
    """
    from local_operator.session.session import Session

    job = _pinned_job()
    job.model_label = EFFECTIVE
    job.model_fallback_reason = "provider failure"
    text = Session._job_result_message("designer1", "the review findings", job).details["text"]
    assert text.startswith("background job 'round1-designer' completed")
    assert f"(pinned {PIN}, ran on {EFFECTIVE} — provider failure)" in text

    # No cause recorded (a restart, or an un-enriched edge): the clause keeps
    # the two labels and drops only the phrase it does not have.
    job.model_fallback_reason = ""
    bare = Session._job_result_message("designer1", "x", job).details["text"]
    assert f"(pinned {PIN}, ran on {EFFECTIVE})" in bare

    # Recovered or unpinned: the row is byte-identical to the one it always
    # read.
    job.model_label = PIN
    recovered = Session._job_result_message("designer1", "x", job).details["text"]
    assert "(pinned" not in recovered
    unpinned = _pinned_job()
    unpinned.requested_model_label = None
    plain = Session._job_result_message("designer1", "x", unpinned).details["text"]
    assert "(pinned" not in plain


def test_the_notice_and_row_carry_the_cross_vendor_clause() -> None:
    """The walk's enriched settle reason — these exact words are what the
    SHIPPED default emits on a cross-vendor descent (the end-to-end string is
    asserted in tests/unit/providers/test_failover.py) — must reach the
    parent notice and the durable completion row VERBATIM.

    This is the disclosure half of the default policy: the child keeps
    running on the substitute, so the reason is the surface that tells the
    operator the substitution was a cross-vendor descent rather than an
    ordinary same-family hop.
    """
    from local_operator.session.session import Session

    reason = (
        "provider failure: quota HTTP 429 "
        "(cross-vendor descent for pinned anthropic/claude-sonnet-5-5)"
    )
    job = _pinned_job()
    emitted: list[Any] = []
    asyncio.run(_relay(job, emitted)(_fallback_event(reason=reason)))

    [notice] = [e for e in emitted if isinstance(e, NoticeEvent)]
    assert reason in notice.text
    assert "cross-vendor descent" in notice.text

    text = Session._job_result_message("designer1", "x", job).details["text"]
    assert f"(pinned {PIN}, ran on {EFFECTIVE} — {reason})" in text


def test_job_stats_reads_the_registration_stamp_off_the_job() -> None:
    """The stats are how the band (and every duck-typed consumer) learns both
    labels; a host whose job predates the fields degrades to ""."""
    stats = job_stats(_pinned_job())
    assert stats.model_label == PIN
    assert stats.requested_model_label == PIN

    legacy = SimpleNamespace(model_label=EFFECTIVE)
    degraded = job_stats(legacy)
    assert degraded.model_label == EFFECTIVE
    assert degraded.requested_model_label == ""
    assert model_fallback_badge(degraded.requested_model_label, degraded.model_label) == ""


# ---------------------------------------------------------------------------
# the parent's wait receipt
# ---------------------------------------------------------------------------


def test_job_summary_names_the_pin_beside_the_effective_model() -> None:
    """(e) The delegating model's own view: ``model=<effective>`` alone let a
    fallback read as the pin it asked for."""
    from local_operator.tools.builtin import _job_summary

    job = SimpleNamespace(
        id="designer1",
        type="task",
        label="round1-designer",
        status="completed",
        model_label=EFFECTIVE,
        requested_model_label=PIN,
        result_text="done",
    )
    text, _details = _job_summary(job, None)
    assert f"model={EFFECTIVE} (pinned {PIN})" in text

    # No divergence (or no pin): today's single spelling, unchanged.
    job.model_label = PIN
    plain, _details = _job_summary(job, None)
    assert f"model={PIN}" in plain and "(pinned" not in plain

    job.requested_model_label = None
    unpinned, _details = _job_summary(job, None)
    assert f"model={PIN}" in unpinned and "(pinned" not in unpinned


# ---------------------------------------------------------------------------
# the registration stamp (the writer that makes all of the above possible)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_launch_stamps_the_requested_model_at_registration(tmp_path, monkeypatch) -> None:
    """The pin label is recorded where ``owns_model`` is: at REGISTRATION.

    A queued job that never starts, and the runner's later effective-label
    overwrite alike, must not erase what the launch asked for — without this
    stamp there is nothing for any of the surfaces above to compare against.
    """
    from tests.unit.session.test_pinned_subagent_model import (
        make_session,
        wait_for,
        write_tiers,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi="openrouter/moonshotai/kimi-k3")
    session = make_session(tmp_path)
    job_id = session._launch_subagent(
        label="designer", prompt="review it", agent="designer", effort="hi"
    )
    job = session.jobs.get(job_id)
    assert job is not None
    assert job.owns_model is True
    assert job.requested_model_label == "openrouter/moonshotai/kimi-k3"
    # The effective label tracks the pin while the child runs on it, and the
    # requested stamp is unmoved by the runner's overwrite.
    await wait_for(lambda: job.status == "completed")
    assert job.model_label == "openrouter/moonshotai/kimi-k3"
    assert job.requested_model_label == "openrouter/moonshotai/kimi-k3"
    await session.dispose()


@pytest.mark.asyncio
async def test_an_unpinned_launch_records_no_requested_model(tmp_path, monkeypatch) -> None:
    """The inherit path writes neither stamp: ``owns_model`` stays False and
    ``requested_model_label`` stays ``None`` — the convention every reader
    above keys on."""
    from tests.unit.session.test_pinned_subagent_model import make_session, wait_for

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    session = make_session(tmp_path)
    job_id = session._launch_subagent(label="coder", prompt="code it")
    job = session.jobs.get(job_id)
    assert job is not None
    assert job.owns_model is False
    assert job.requested_model_label is None
    # Both halves of the pin stamp stay unset: there is no pin to ask for a
    # level, so the receipt has no effort clause to build either.
    assert job.requested_effort is None
    await wait_for(lambda: job.status == "completed")
    assert job.requested_model_label is None
    assert job.requested_effort is None
    await session.dispose()


def test_the_wire_row_carries_the_pin_to_an_attached_viewer() -> None:
    """An attached viewer builds its job rows via ``JobState.from_job``; the
    band there must be able to render the same badge, and an unpinned row's
    ``None`` must survive the strict validation (the sidecar shape)."""
    from local_operator.session.frontend_state import JobState

    job = _pinned_job()
    job.model_label = EFFECTIVE  # the route has moved it off the pin
    wire = JobState.from_job(job)
    assert wire.requested_model_label == PIN
    assert wire.model_label == EFFECTIVE
    assert model_fallback_badge(wire.requested_model_label, wire.model_label) != ""

    unpinned = JobState.from_job(SimpleNamespace(model_label="test/m"))
    assert unpinned.requested_model_label is None


# ---------------------------------------------------------------------------
# the effort half of the same disclosure (design §6, #2428)
# ---------------------------------------------------------------------------


def _effort_pinned_job(level: str | None = "xhigh") -> SimpleNamespace:
    """A pinned row that ASKED for a reasoning level.

    ``requested_effort`` is what the launch records off the resolved spec — the
    level a ``{model, effort}`` tier (#2428) carries — and, like
    ``requested_model_label``, it is registration-stamped and never overwritten;
    the runner's later effective write must not be able to erase it.
    """
    job = _pinned_job()
    job.requested_effort = level
    return job


@pytest.mark.asyncio
async def test_a_dropped_level_is_named_by_the_notice_and_the_receipt(
    tmp_path, monkeypatch
) -> None:
    """Plan §6 PR B-1, through the real writers end to end.

    A hop keeps the requested level only where the target's ladder accepts it
    (``failover.spec_for_target``), so a pin launched at ``xhigh`` can come back
    thinking at its substitute's own default. Both writers are exercised —
    the launch's registration stamp and the relay's descent edge — because each
    can be individually right and jointly useless: a stamp no reader asks for,
    or a clause comparing two permanently empty fields.
    """
    from local_operator.session.session import Session
    from tests.unit.session.test_pinned_subagent_model import (
        make_session,
        wait_for,
        write_tiers,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi={"model": PIN, "effort": "xhigh"})
    session = make_session(tmp_path)
    job_id = session._launch_subagent(
        label="designer", prompt="review it", agent="designer", effort="hi"
    )
    job = session.jobs.get(job_id)
    assert job is not None
    assert job.requested_model_label == PIN  # the pin the launch resolved
    assert job.requested_effort == "xhigh"  # the LEVEL that pin runs at
    await wait_for(lambda: job.status == "completed")
    # The runner's effective-label write does not touch the stamp: it is the
    # only record of what was asked for once a hop has moved the child.
    assert job.model_label == PIN
    assert job.requested_effort == "xhigh"

    emitted: list[Any] = []
    # ``deepseek/deepseek-flash`` exposes no effort knob (``effort_support``
    # answers None), so the hop's own event carries no level — the drop exactly
    # as the failover driver produces it.
    await _relay(job, emitted)(_fallback_event(effort=None))
    assert job.model_fallback is True
    assert job.model_fallback_effort is None

    [notice] = [e for e in emitted if isinstance(e, NoticeEvent)]
    assert ", effort xhigh → model default" in notice.text
    # Both relations in one sentence, in one order: what it ran on, then what it
    # ran AT, then the cause.
    assert (
        "pinned Claude\u00a0Sonnet\u00a05.5\u00a0→\u00a0DeepSeek\u00a0V4.1\u00a0Flash, effort xhigh"
        in (notice.text)
    )

    text = Session._job_result_message("designer1", "the findings", job).details["text"]
    assert (
        f"(pinned {PIN}, ran on {EFFECTIVE}, effort xhigh → model default — provider failure)"
        in text
    )

    # A target that HAS a ladder but a different rung names that rung instead —
    # "model default" is the no-knob case, not a stand-in for "not the one you
    # asked for".
    await _relay(job, emitted)(_fallback_event(effort="medium"))
    assert job.model_fallback_effort == "medium"
    lowered = Session._job_result_message("designer1", "the findings", job).details["text"]
    assert "effort xhigh → medium — provider failure)" in lowered
    await session.dispose()


def test_a_hop_that_keeps_the_level_adds_no_effort_clause() -> None:
    """Plan §6 PR B-2: the level that survived is not news.

    The descent is still announced — the model DID change — but the sentence
    must not grow a clause for a fact that is unchanged, which is what keeps the
    clause a signal rather than part of the boilerplate.
    """
    from local_operator.session.session import Session

    job = _effort_pinned_job()
    emitted: list[Any] = []
    asyncio.run(_relay(job, emitted)(_fallback_event(effort="xhigh")))

    [notice] = [e for e in emitted if isinstance(e, NoticeEvent)]
    assert "effort" not in notice.text
    assert "DeepSeek\u00a0V4.1\u00a0Flash — provider failure." in notice.text
    assert job.model_fallback_effort == "xhigh"

    text = Session._job_result_message("designer1", "x", job).details["text"]
    assert f"(pinned {PIN}, ran on {EFFECTIVE} — provider failure)" in text
    assert "effort" not in text


def test_the_recovery_edge_clears_the_effort_clause() -> None:
    """Plan §6 PR B-3: the clause lives exactly as long as the substitution.

    A level is only "dropped" while the model serving is the substitute; once
    the pin serves again the child runs at the level it asked for, so a clause
    left behind would report a loss that has ended. The clause's presence BEFORE
    the recovery is asserted too — otherwise clearing an absent clause would
    pass this test vacuously.
    """
    from local_operator.session.session import Session

    job = _effort_pinned_job()
    relay = _relay(job, [])
    asyncio.run(relay(_fallback_event(effort=None)))
    assert job.model_fallback is True
    assert (
        ", effort xhigh → model default"
        in Session._job_result_message("designer1", "x", job).details["text"]
    )

    asyncio.run(relay(_recovery_event()))
    assert job.model_fallback is False
    assert job.model_fallback_effort is None
    recovered = Session._job_result_message("designer1", "x", job).details["text"]
    assert "effort" not in recovered and "(pinned" not in recovered


@pytest.mark.asyncio
async def test_a_tier_with_no_level_stamps_no_requested_effort(tmp_path, monkeypatch) -> None:
    """The negative arm of the stamp, and the reason it is not simply "whatever
    the spec says".

    A bare-selector tier resolves to a spec sitting ON its model's own default
    (``reasoning_default_effort`` — ``high`` for Anthropic's 5-series), which is
    the level the child would run at anyway. Stamping it would make the receipt
    assert the operator asked for ``high`` and then announce a "drop" the first
    time a hop landed on a model with any other default — a substitution stated
    as a loss of something nobody chose.
    """
    from tests.unit.session.test_pinned_subagent_model import (
        make_session,
        wait_for,
        write_tiers,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi=PIN)
    session = make_session(tmp_path)
    job_id = session._launch_subagent(
        label="designer", prompt="review it", agent="designer", effort="hi"
    )
    job = session.jobs.get(job_id)
    assert job is not None
    assert job.owns_model is True
    assert job.requested_model_label == PIN
    assert job.requested_effort is None
    await wait_for(lambda: job.status == "completed")
    await session.dispose()


def test_a_two_hop_episode_leaves_the_notice_on_the_first_hop() -> None:
    """Review round 1, MINOR 1 / QA Q1: the notice is the ANNOUNCEMENT, the row
    is the RECORD.

    The notice fires once per fallback episode, on the first descent, while the
    row's effort is rewritten on every hop — so a second hop that clamps the
    level further, or restores it, moves the durable row and leaves the notice
    as it was spoken. Both directions are pinned here, because both are
    reachable against a real chain and stating only the convenient one would
    leave the other to be discovered as a contradiction. This is why the relay's
    comment and the notice's docstring say which surface owns which fact.
    """
    from local_operator.session.session import Session

    # Arm A: hop 1 keeps the level, hop 2 clamps it away. The notice — built for
    # hop 1 — mentions no effort; the row, written by hop 2, names the drop.
    kept_then_dropped = _effort_pinned_job()
    emitted: list[Any] = []
    relay = _relay(kept_then_dropped, emitted)
    asyncio.run(relay(_fallback_event(effort="xhigh")))
    asyncio.run(relay(_fallback_event(effort=None)))
    notices = [e for e in emitted if isinstance(e, NoticeEvent)]
    assert len(notices) == 1, "one episode, one announcement"
    assert "effort" not in notices[0].text
    assert kept_then_dropped.model_fallback_effort is None
    row = Session._job_result_message("designer1", "x", kept_then_dropped).details["text"]
    assert f"(pinned {PIN}, ran on {EFFECTIVE}, effort xhigh → model default" in row

    # Arm B: the reverse. The notice names the level the descent cost; the row is
    # silent because the child ended up back at the level it asked for.
    dropped_then_restored = _effort_pinned_job()
    emitted_b: list[Any] = []
    relay_b = _relay(dropped_then_restored, emitted_b)
    asyncio.run(relay_b(_fallback_event(effort=None)))
    asyncio.run(relay_b(_fallback_event(effort="xhigh")))
    [notice_b] = [e for e in emitted_b if isinstance(e, NoticeEvent)]
    assert ", effort xhigh → model default" in notice_b.text
    assert dropped_then_restored.model_fallback_effort == "xhigh"
    row_b = Session._job_result_message("designer1", "x", dropped_then_restored).details["text"]
    assert f"(pinned {PIN}, ran on {EFFECTIVE}" in row_b
    assert "effort" not in row_b


@pytest.mark.asyncio
async def test_a_level_equal_to_the_origin_default_is_not_stamped(tmp_path, monkeypatch) -> None:
    """Review round 1, MINOR 2 / QA Q2: the case this leaves silent, pinned as a
    decision rather than an oversight.

    ``effort: high`` on a model whose own default is ``high`` — the value an
    operator is likeliest to write — is indistinguishable from asking for
    nothing by the time the spec exists: ``_with_tier_effort`` sees the clamp
    land on the level the spec is already at and returns it untouched. So the
    hop that follows adds no clause, even though it may well have dropped the
    level. That matches ``spec_for_target``'s own rule (asking for the default
    is asking for omission), and the route out — if it ever matters — is the
    resolution-SOURCE argument ``_requested_effort``'s docstring names, not a
    second reader guessing here.
    """
    from local_operator.session.session import Session
    from tests.unit.session.test_pinned_subagent_model import (
        make_session,
        wait_for,
        write_tiers,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi={"model": PIN, "effort": "high"})
    session = make_session(tmp_path)
    job_id = session._launch_subagent(
        label="designer", prompt="review it", agent="designer", effort="hi"
    )
    job = session.jobs.get(job_id)
    assert job is not None
    assert job.requested_model_label == PIN
    assert job.requested_effort is None, "equal to the model's own default"
    await wait_for(lambda: job.status == "completed")

    emitted: list[Any] = []
    await _relay(job, emitted)(_fallback_event(effort=None))
    # The edge is real and recorded; only the level it dropped had no stamp to
    # compare against, which is what makes the silence this test's subject.
    assert job.model_fallback is True
    assert job.model_fallback_effort is None
    [notice] = [e for e in emitted if isinstance(e, NoticeEvent)]
    assert "effort" not in notice.text
    row = Session._job_result_message("designer1", "x", job).details["text"]
    assert f"(pinned {PIN}, ran on {EFFECTIVE} — provider failure)" in row
    assert "effort" not in row
    await session.dispose()
