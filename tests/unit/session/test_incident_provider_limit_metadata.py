"""Provider-limit evidence persisted beside a session incident.

The desktop renders historical transcript rows without fetching account state.
These tests drive the real ``Session.journal_incident`` write and read its
transcript payload back; no renderer or live provider is involved.
"""

from __future__ import annotations

import json
import socket
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from local_operator.harness.message_types import SESSION_INCIDENT_MESSAGE_TYPE
from local_operator.harness.types import (
    CustomMessage,
    ModelSpec,
    ProviderFailure,
    StreamModelEvent,
)
from local_operator.providers import quota_evidence as qe
from local_operator.providers import radient_recovery as rr
from local_operator.providers.auth_store import AuthStore, OAuthAccess
from local_operator.providers.controller import ProviderController
from local_operator.providers.failover import ProviderError, stream_with_failover
from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
from local_operator.providers.usage_cache import (
    USAGE_REPORT_TTL_MS,
    UsageCacheStore,
    fingerprint_accounts,
    provider_cache_key,
)
from local_operator.session_factory import attach_auth_dispose

from .test_session import MODEL, ScriptedStream, make_session

NOW_MS = 1_800_000_000_000


def _incident_details(tmp_path: Path) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in (tmp_path / "sess" / "transcript.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    incidents = [
        row
        for row in rows
        if row.get("payload", {}).get("custom_type") == SESSION_INCIDENT_MESSAGE_TYPE
    ]
    assert incidents, "no session incident was journalled"
    details = incidents[-1]["payload"]["details"]
    assert isinstance(details, dict)
    return details


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in (
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
        "KIMI_API_KEY",
        "MOONSHOT_API_KEY",
        "OPENAI_API_KEY",
        "RADIENT_API_KEY",
        "XAI_API_KEY",
        "ZAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("local_operator.session.session.time.time", lambda: NOW_MS / 1000.0)
    rr.reset_recovery_cache()
    yield
    rr.reset_recovery_cache()


def _window(
    provider: str,
    *,
    identity: str | None,
    fraction: float,
    fetched_at: int,
    resets_at_ms: int | None,
) -> UsageReport:
    return UsageReport(
        provider=provider,
        fetched_at=fetched_at,
        identity=identity,
        limits=[
            UsageLimit(
                id=f"{provider}:window",
                label="5 hour",
                amount=UsageAmount(
                    used=fraction * 100.0,
                    limit=100.0,
                    used_fraction=fraction,
                    unit="percent",
                ),
                window="5 hour",
                resets_at_ms=resets_at_ms,
                shared=True,
            )
        ],
    )


def _balance(
    provider: str,
    *,
    identity: str | None = None,
    remaining: float,
    fetched_at: int,
    resets_at_ms: int | None = None,
) -> UsageReport:
    return UsageReport(
        provider=provider,
        fetched_at=fetched_at,
        identity=identity,
        limits=[
            UsageLimit(
                id=f"{provider}:balance",
                label="Credit balance (USD)",
                amount=UsageAmount(remaining=remaining, unit="usd"),
                window="lifetime",
                resets_at_ms=resets_at_ms,
                shared=True,
            )
        ],
    )


class _CachedRig:
    """Real auth/usage stores with synthetic credentials and reports only."""

    def __init__(self, tmp_path: Path, provider: str, credentials: list[dict[str, Any]]) -> None:
        root = tmp_path / "config"
        root.mkdir()
        self.store = AuthStore(root / "auth.db", config_dir=root)
        for credential in credentials:
            self.store.upsert_credential(provider, credential)
        self.writer = UsageCacheStore(root / "usage_cache.db")
        self.controller = ProviderController(self.store, root, usage_cache=self.writer)

    def key(self, provider: str) -> str:
        return self.controller._usage_cache_key(provider)

    def seed(
        self,
        provider: str,
        reports: list[UsageReport],
        *,
        expires_at_ms: int = NOW_MS + USAGE_REPORT_TTL_MS,
    ) -> None:
        self.writer.set(self.key(provider), provider, reports, expires_at_ms=expires_at_ms)

    def checkpoint(self) -> None:
        connection = self.writer._connect()
        assert connection is not None
        connection.execute("PRAGMA wal_autocheckpoint=0")
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    @property
    def wal_path(self) -> Path:
        path = self.writer.db_path
        return path.with_suffix(path.suffix + "-wal")

    def close(self) -> None:
        self.controller.close()
        if not self.store.closed:
            self.store.close()


async def _journal(
    tmp_path: Path,
    raw: str,
    *,
    provider: str,
    model: str,
    selected_provider: str | None = None,
    selected_model: str | None = None,
    failover_from: str = "",
    rendered: str = "",
    provider_failure: ProviderFailure | None = None,
    auth_store: AuthStore | None = None,
    evidence_monkeypatch: pytest.MonkeyPatch | None = None,
    evidence_setup: Callable[[pytest.MonkeyPatch], None] | None = None,
) -> dict[str, Any]:
    selected = MODEL.model_copy(
        update={
            "provider": selected_provider or provider,
            "model_id": selected_model or model,
        }
    )
    session = make_session(tmp_path, ScriptedStream([]), model=selected)
    if auth_store is not None:
        attach_auth_dispose(session, auth_store)
    try:
        incident: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "failover_from": failover_from,
            "rendered": rendered,
            "provider_failure": provider_failure,
        }
        if evidence_monkeypatch is not None and evidence_setup is not None:
            # Session startup/teardown has unrelated provider probes. Guard ONLY
            # the evidence collection inside journal_incident.
            with evidence_monkeypatch.context() as scoped:
                evidence_setup(scoped)
                landed = await session.journal_incident(raw, **incident)
        else:
            landed = await session.journal_incident(raw, **incident)
        assert landed is True
        details = _incident_details(tmp_path)
        live = [
            message
            for message in session._context.messages
            if isinstance(message, CustomMessage)
            and message.custom_type == SESSION_INCIDENT_MESSAGE_TYPE
        ]
        assert live and live[-1].details == details
        return details
    finally:
        await session.dispose()


class _Auth:
    async def get_api_key(self, provider: str, session_id: str | None = None, **kwargs: Any) -> str:
        return "synthetic-key"

    def rotate_sibling(self, *args: Any, **kwargs: Any) -> bool:
        return False


class _BillingWalk:
    """Real failover path whose text classifier and typed kind disagree."""

    def __init__(
        self,
        error: ProviderError,
        provider: str = "deepseek",
        model_id: str = "deepseek-chat",
    ) -> None:
        self.error = error
        self.provider = provider
        self.model_id = model_id

    def __call__(self, request: Any, signal: Any) -> Any:
        routed = request.model_copy(
            update={"model": ModelSpec(provider=self.provider, model_id=self.model_id)}
        )
        error = self.error

        async def client_for(spec: ModelSpec) -> Any:
            class _Client:
                async def stream(self, request: Any, api_key: str, oauth_access: Any = None) -> Any:
                    yield StreamModelEvent(model=spec)
                    raise error

            return _Client()

        async def gen() -> Any:
            async for event in stream_with_failover(
                routed,
                _Auth(),
                {"retry": {"baseDelayMs": 1, "maxRetries": 0, "fallbackChains": {"default": []}}},
                client_for,
            ):
                yield event

        return gen()


@pytest.mark.asyncio
async def test_direct_billing_incident_carries_provider_limit_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A typed billing refusal needs no usage fetch to explain an empty API account."""
    monkeypatch.setattr("local_operator.session.session.time.time", lambda: NOW_MS / 1000.0)
    model = MODEL.model_copy(update={"provider": "deepseek", "model_id": "deepseek-chat"})
    session = make_session(tmp_path, ScriptedStream([]), model=model)
    try:
        landed = await session.journal_incident(
            "out of credits (HTTP 402): insufficient credits",
            provider="deepseek",
            model="deepseek-chat",
        )
        details = _incident_details(tmp_path)
    finally:
        await session.dispose()

    assert landed is True
    assert details["provider_limit"] == {
        "version": 1,
        "provider": "deepseek",
        "model_id": "deepseek-chat",
        "brand": "DeepSeek",
        "state": "depleted",
        "kind": "balance",
        "resets_at_ms": None,
        "observed_at_ms": NOW_MS,
        "evidence_at_ms": NOW_MS,
        "source": "incident",
    }


def _expect_direct(
    details: dict[str, Any],
    *,
    provider: str,
    model: str,
    brand: str,
    kind: str = "balance",
) -> None:
    assert details["provider_limit"] == {
        "version": 1,
        "provider": provider,
        "model_id": model,
        "brand": brand,
        "state": "depleted",
        "kind": kind,
        "resets_at_ms": None,
        "observed_at_ms": NOW_MS,
        "evidence_at_ms": NOW_MS,
        "source": "incident",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "status", "raw"),
    [
        ("billing", 403, "provider refused the request"),
        ("quota", 402, "rate limit or quota exceeded (HTTP 402): insufficient credits"),
    ],
)
async def test_matching_typed_failure_is_direct_billing_evidence(
    tmp_path: Path, *, kind: str, status: int, raw: str
) -> None:
    failure = ProviderFailure(
        provider="deepseek", model_id="deepseek-chat", kind=kind, status=status
    )
    details = await _journal(
        tmp_path,
        raw,
        provider="deepseek",
        model="deepseek-chat",
        provider_failure=failure,
    )
    _expect_direct(details, provider="deepseek", model="deepseek-chat", brand="DeepSeek")


@pytest.mark.asyncio
async def test_typed_failure_and_provider_limit_details_coexist_without_touching_prose(
    tmp_path: Path,
) -> None:
    """Both additive blocks land from ONE call, under their own keys.

    Main's ``details["provider_failure"]`` (typed request evidence for the
    Switch Model CTA) and this PR's ``details["provider_limit"]`` (account-level
    quota metadata) are independent consumers of the same typed failure. A merge
    that kept only one writer would still pass every single-block test, so pin
    the pair together, and pin that neither alters the prose ``text``/``raw``
    that ``incidents.classify_incident`` and the model context replay.
    """
    raw = "out of credits (HTTP 402): insufficient credits"
    failure = ProviderFailure(
        provider="deepseek", model_id="deepseek-chat", kind="billing", status=402
    )
    (tmp_path / "typed").mkdir()
    (tmp_path / "plain").mkdir()
    typed = await _journal(
        tmp_path / "typed",
        raw,
        provider="deepseek",
        model="deepseek-chat",
        provider_failure=failure,
    )
    plain = await _journal(tmp_path / "plain", raw, provider="deepseek", model="deepseek-chat")

    _expect_direct(typed, provider="deepseek", model="deepseek-chat", brand="DeepSeek")
    payload = typed["provider_failure"]
    assert payload["version"] == 1
    assert (payload["provider"], payload["model_id"]) == ("deepseek", "deepseek-chat")
    assert (payload["kind"], payload["status"]) == ("billing", 402)
    # The typed block is a PRODUCT of the typed failure; with none supplied it is
    # absent, and the prose is byte-identical either way.
    assert "provider_failure" not in plain
    assert (typed["text"], typed["raw"]) == (plain["text"], plain["raw"])


@pytest.mark.asyncio
async def test_real_failed_turn_threads_typed_evidence_and_failover_attribution(
    tmp_path: Path,
) -> None:
    # The rendered 403 classifies as auth, while the request's typed kind is
    # billing. Metadata must come from the typed event, not a second text parse.
    error = ProviderError(403, "account policy", retryable=False, kind="billing")
    session = make_session(tmp_path, _BillingWalk(error), model=MODEL)
    try:
        await session.prompt("synthetic billing refusal")
        details = _incident_details(tmp_path)
    finally:
        await session.dispose()

    assert "] auth:" in details["text"].splitlines()[0]
    assert "after failing over from test/m" in details["text"]
    _expect_direct(details, provider="deepseek", model="deepseek-chat", brand="DeepSeek")


@pytest.mark.asyncio
async def test_radient_direct_402_preserves_its_special_kind_and_remedy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def remedy() -> str:
        return "synthetic Radient recovery"

    monkeypatch.setattr(rr, "usage_limit_recovery_line", remedy)
    failure = ProviderFailure(provider="radient", model_id="auto", kind="quota", status=402)
    details = await _journal(
        tmp_path,
        "out of credits (HTTP 402): insufficient credits",
        provider="radient",
        model="auto",
        provider_failure=failure,
    )

    _expect_direct(details, provider="radient", model="auto", brand="Radient", kind="radient")
    assert details["text"].endswith("synthetic Radient recovery")


@pytest.mark.asyncio
async def test_radient_promo_policy_refusal_is_not_mislabeled_as_depletion(
    tmp_path: Path,
) -> None:
    failure = ProviderFailure(provider="radient", model_id="auto", kind="billing", status=403)
    details = await _journal(
        tmp_path,
        "promo_verification_required (HTTP 403): account policy",
        provider="radient",
        model="auto",
        provider_failure=failure,
    )
    assert "provider_limit" not in details
    assert "promo_verification_required" in details["text"]


@pytest.mark.asyncio
async def test_old_caller_without_explicit_attribution_keeps_the_exact_old_shape(
    tmp_path: Path,
) -> None:
    model = MODEL.model_copy(update={"provider": "deepseek", "model_id": "deepseek-chat"})
    session = make_session(tmp_path, ScriptedStream([]), model=model)
    try:
        assert await session.journal_incident("out of credits (HTTP 402): insufficient credits")
        details = _incident_details(tmp_path)
    finally:
        await session.dispose()
    assert set(details) == {"text", "raw"}


@pytest.mark.asyncio
async def test_rendered_harness_notice_does_not_gain_provider_metadata(
    tmp_path: Path,
) -> None:
    details = await _journal(
        tmp_path,
        "out of credits (HTTP 402): insufficient credits",
        provider="deepseek",
        model="deepseek-chat",
        rendered="[session incident] cut off",
    )
    assert details["text"] == "[session incident] cut off"
    assert "provider_limit" not in details


@pytest.mark.asyncio
async def test_unknown_provider_omits_uncertain_metadata(tmp_path: Path) -> None:
    details = await _journal(
        tmp_path,
        "out of credits (HTTP 402): insufficient credits",
        provider="not-registered",
        model="synthetic-model",
    )
    assert "provider_limit" not in details


@pytest.mark.asyncio
async def test_guarded_definite_cached_subscription_uses_latest_committed_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    email = "synthetic@example.invalid"
    rig = _CachedRig(
        tmp_path,
        "anthropic",
        [{"type": "oauth", "access": "synthetic", "refresh": "synthetic-r", "email": email}],
    )
    try:
        reset = NOW_MS + 3_600_000
        rig.seed(
            "anthropic",
            [
                _window(
                    "anthropic",
                    identity=email,
                    fraction=0.25,
                    fetched_at=NOW_MS - 10_000,
                    resets_at_ms=reset,
                )
            ],
        )
        rig.checkpoint()
        rig.seed(
            "anthropic",
            [
                _window(
                    "anthropic",
                    identity=email,
                    fraction=1.0,
                    fetched_at=NOW_MS - 5_000,
                    resets_at_ms=reset,
                )
            ],
        )
        key = rig.key("anthropic")

        # Negative control: an immutable display snapshot sees only the old,
        # healthy main-file row. The incident reader must see the new commit.
        display = UsageCacheStore(rig.writer.db_path, read_only=True)
        try:
            old = display.get(key, include_expired=True)
            assert old is not None
            assert old[0].limits[0].amount.fraction() == 0.25
            assert rig.wal_path.stat().st_size > 0
        finally:
            display.close()

        observed: dict[str, list[str]] = {}

        def setup(scoped: pytest.MonkeyPatch) -> None:
            observed["side_effects"] = _side_effect_guards(scoped)

        details = await _journal(
            tmp_path,
            "429 too many requests",
            provider="anthropic",
            model="claude-synthetic",
            auth_store=rig.store,
            evidence_monkeypatch=monkeypatch,
            evidence_setup=setup,
        )

        assert observed["side_effects"] == []
        assert details["provider_limit"] == {
            "version": 1,
            "provider": "anthropic",
            "model_id": "claude-synthetic",
            "brand": "Anthropic",
            "state": "limit_reached",
            "kind": "subscription",
            "resets_at_ms": reset,
            "observed_at_ms": NOW_MS,
            "evidence_at_ms": NOW_MS - 5_000,
            "source": "cached",
        }
    finally:
        rig.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("environment_only", [False, True])
async def test_cached_api_key_only_credit_depletion_is_intentionally_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, environment_only: bool
) -> None:
    if environment_only:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-deepseek-key")
    rig = _CachedRig(
        tmp_path,
        "deepseek",
        [] if environment_only else [{"type": "api_key", "key": "synthetic-deepseek-key"}],
    )
    try:
        rig.seed(
            "deepseek",
            [_balance("deepseek", remaining=0.0, fetched_at=NOW_MS - 2_000)],
        )
        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="deepseek",
            model="deepseek-chat",
            auth_store=rig.store,
        )
        # Stored-OAuth subscription evidence is the only cached emitted path.
        assert "provider_limit" not in details
    finally:
        rig.close()


@pytest.mark.asyncio
async def test_cached_stored_oauth_balance_is_intentionally_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    email = "a@example.invalid"
    rig = _CachedRig(
        tmp_path,
        "kimi",
        [{"type": "oauth", "access": "synthetic-a", "refresh": "r-a", "email": email}],
    )
    try:
        rig.seed(
            "kimi",
            [_balance("kimi", identity=email, remaining=0.0, fetched_at=NOW_MS - 2_000)],
        )
        verdicts: list[Any] = []
        real_evaluate = qe.evaluate_quota_notice

        def setup(scoped: pytest.MonkeyPatch) -> None:
            def evaluate_spy(*args: Any, **kwargs: Any) -> Any:
                verdict = real_evaluate(*args, **kwargs)
                verdicts.append(verdict)
                return verdict

            scoped.setattr(qe, "evaluate_quota_notice", evaluate_spy)

        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="kimi",
            model="kimi-k2",
            auth_store=rig.store,
            evidence_monkeypatch=monkeypatch,
            evidence_setup=setup,
        )
        # Exact identities are necessary but not sufficient: cached output is
        # subscription-only; direct typed billing owns balance/credit metadata.
        assert [verdict.kind for verdict in verdicts] == ["balance"]
        assert "provider_limit" not in details
    finally:
        rig.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["healthy", "unknown", "stale", "rolled-over", "future", "missing"]
)
async def test_non_definite_cached_evidence_preserves_neutral_behavior(
    tmp_path: Path, *, case: str
) -> None:
    rig = _CachedRig(
        tmp_path,
        "deepseek",
        [{"type": "api_key", "key": "synthetic-deepseek-key"}],
    )
    try:
        report: UsageReport | None = None
        if case == "healthy":
            report = _window(
                "deepseek",
                identity=None,
                fraction=0.25,
                fetched_at=NOW_MS - 1_000,
                resets_at_ms=NOW_MS + 3_600_000,
            )
        elif case == "unknown":
            report = _balance("deepseek", remaining=5.0, fetched_at=NOW_MS - 1_000)
        elif case == "stale":
            report = _balance(
                "deepseek",
                remaining=0.0,
                fetched_at=NOW_MS - USAGE_REPORT_TTL_MS - 1,
            )
        elif case == "rolled-over":
            report = _window(
                "deepseek",
                identity=None,
                fraction=1.0,
                fetched_at=NOW_MS - 1_000,
                resets_at_ms=NOW_MS - 1,
            )
        elif case == "future":
            report = _balance("deepseek", remaining=0.0, fetched_at=NOW_MS + 1)
        if report is not None:
            rig.seed("deepseek", [report])

        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="deepseek",
            model="deepseek-chat",
            auth_store=rig.store,
        )
        assert "provider_limit" not in details
        assert "rate-limit:" in details["text"]
    finally:
        rig.close()


@pytest.mark.asyncio
async def test_one_healthy_sibling_account_suppresses_metadata(tmp_path: Path) -> None:
    accounts = ["a@example.invalid", "b@example.invalid"]
    rig = _CachedRig(
        tmp_path,
        "anthropic",
        [
            {"type": "oauth", "access": "synthetic-a", "refresh": "r-a", "email": accounts[0]},
            {"type": "oauth", "access": "synthetic-b", "refresh": "r-b", "email": accounts[1]},
        ],
    )
    try:
        rig.seed(
            "anthropic",
            [
                _window(
                    "anthropic",
                    identity=accounts[0],
                    fraction=1.0,
                    fetched_at=NOW_MS - 2_000,
                    resets_at_ms=NOW_MS + 3_600_000,
                ),
                _window(
                    "anthropic",
                    identity=accounts[1],
                    fraction=0.25,
                    fetched_at=NOW_MS - 2_000,
                    resets_at_ms=NOW_MS + 3_600_000,
                ),
            ],
        )
        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="anthropic",
            model="claude-synthetic",
            auth_store=rig.store,
        )
        assert "provider_limit" not in details
    finally:
        rig.close()


@pytest.mark.asyncio
async def test_all_depleted_accounts_carry_the_oldest_supporting_evidence(
    tmp_path: Path,
) -> None:
    accounts = ["a@example.invalid", "b@example.invalid"]
    rig = _CachedRig(
        tmp_path,
        "anthropic",
        [
            {"type": "oauth", "access": "synthetic-a", "refresh": "r-a", "email": accounts[0]},
            {"type": "oauth", "access": "synthetic-b", "refresh": "r-b", "email": accounts[1]},
        ],
    )
    try:
        later_reset = NOW_MS + 7_200_000
        earlier_reset = NOW_MS + 3_600_000
        rig.seed(
            "anthropic",
            [
                _window(
                    "anthropic",
                    identity=accounts[0],
                    fraction=1.0,
                    fetched_at=NOW_MS - 4_000,
                    resets_at_ms=later_reset,
                ),
                _window(
                    "anthropic",
                    identity=accounts[1],
                    fraction=1.0,
                    fetched_at=NOW_MS - 3_000,
                    resets_at_ms=earlier_reset,
                ),
            ],
        )
        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="anthropic",
            model="claude-synthetic",
            auth_store=rig.store,
        )
        assert details["provider_limit"] == {
            "version": 1,
            "provider": "anthropic",
            "model_id": "claude-synthetic",
            "brand": "Anthropic",
            "state": "limit_reached",
            "kind": "subscription",
            "resets_at_ms": earlier_reset,
            "observed_at_ms": NOW_MS,
            "evidence_at_ms": NOW_MS - 4_000,
            "source": "cached",
        }
    finally:
        rig.close()


@pytest.mark.asyncio
async def test_mixed_oauth_and_api_key_credentials_omit_ambiguous_metadata(
    tmp_path: Path,
) -> None:
    email = "synthetic@example.invalid"
    rig = _CachedRig(
        tmp_path,
        "kimi",
        [
            {"type": "oauth", "access": "synthetic", "refresh": "synthetic-r", "email": email},
            {"type": "api_key", "key": "synthetic-kimi-key"},
        ],
    )
    try:
        rig.seed(
            "kimi",
            [_balance("kimi", identity=email, remaining=0.0, fetched_at=NOW_MS - 1_000)],
        )
        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="kimi",
            model="kimi-synthetic",
            auth_store=rig.store,
        )
        assert "provider_limit" not in details
    finally:
        rig.close()


@pytest.mark.asyncio
async def test_evidence_exception_still_journals_and_closes_the_controller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _CachedRig(
        tmp_path,
        "deepseek",
        [{"type": "api_key", "key": "synthetic-deepseek-key"}],
    )
    try:
        rig.seed(
            "deepseek",
            [_balance("deepseek", remaining=0.0, fetched_at=NOW_MS - 1_000)],
        )
        real_cached = ProviderController.cached_usage_reports
        real_close = ProviderController.close
        closed: list[bool] = []

        def cached_spy(controller: ProviderController, provider: str | None = None) -> Any:
            if getattr(controller._usage_cache, "_wal_aware", False):
                raise RuntimeError("synthetic evidence read failure")
            return real_cached(controller, provider)

        def close_spy(controller: ProviderController) -> None:
            if getattr(controller._usage_cache, "_wal_aware", False):
                closed.append(True)
            real_close(controller)

        monkeypatch.setattr(ProviderController, "cached_usage_reports", cached_spy)
        monkeypatch.setattr(ProviderController, "close", close_spy)

        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="deepseek",
            model="deepseek-chat",
            auth_store=rig.store,
        )
        assert "provider_limit" not in details
        assert "rate-limit:" in details["text"]
        assert closed == [True]
    finally:
        rig.close()


@pytest.mark.asyncio
async def test_credential_read_fault_cannot_select_empty_account_cache_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-M1: an unreadable real account must never read the empty-account row."""
    rig = _CachedRig(
        tmp_path,
        "deepseek",
        [{"type": "api_key", "key": "synthetic-deepseek-key"}],
    )
    try:
        real_key = rig.key("deepseek")
        empty_key = provider_cache_key("deepseek", fingerprint_accounts([]))
        assert real_key != empty_key
        rig.writer.set(
            real_key,
            "deepseek",
            [
                _window(
                    "deepseek",
                    identity=None,
                    fraction=0.25,
                    fetched_at=NOW_MS - 1_000,
                    resets_at_ms=NOW_MS + 3_600_000,
                )
            ],
            expires_at_ms=NOW_MS + USAGE_REPORT_TTL_MS,
        )
        rig.writer.set(
            empty_key,
            "deepseek",
            [_balance("deepseek", remaining=0.0, fetched_at=NOW_MS - 1_000)],
            expires_at_ms=NOW_MS + USAGE_REPORT_TTL_MS,
        )
        model = MODEL.model_copy(update={"provider": "deepseek", "model_id": "deepseek-chat"})
        session = make_session(tmp_path, ScriptedStream([]), model=model)
        attach_auth_dispose(session, rig.store)
        try:
            await session.journal_incident(
                "429 quota exceeded", provider="deepseek", model="deepseek-chat"
            )
            baseline = _incident_details(tmp_path)

            def read_fault(*args: Any, **kwargs: Any) -> Any:
                raise sqlite3.OperationalError("synthetic credential read fault")

            monkeypatch.setattr(rig.store, "list_credentials", read_fault)
            await session.journal_incident(
                "429 quota exceeded", provider="deepseek", model="deepseek-chat"
            )
            faulted = _incident_details(tmp_path)
        finally:
            await session.dispose()

        assert "provider_limit" not in baseline
        assert "provider_limit" not in faulted
    finally:
        rig.close()


@pytest.mark.asyncio
async def test_silent_inventory_failure_cannot_use_empty_account_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty-looking result is not authoritative when inventory is unknown."""
    rig = _CachedRig(
        tmp_path,
        "deepseek",
        [{"type": "api_key", "key": "synthetic-deepseek-key"}],
    )
    try:
        empty_key = provider_cache_key("deepseek", fingerprint_accounts([]))
        rig.writer.set(
            empty_key,
            "deepseek",
            [_balance("deepseek", remaining=0.0, fetched_at=NOW_MS - 1_000)],
            expires_at_ms=NOW_MS + USAGE_REPORT_TTL_MS,
        )
        monkeypatch.setattr(rig.store, "list_credentials", lambda *args, **kwargs: [])
        monkeypatch.setattr(rig.store, "current_credential_ids", lambda provider: None)
        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="deepseek",
            model="deepseek-chat",
            auth_store=rig.store,
        )
        assert "provider_limit" not in details
    finally:
        rig.close()


@pytest.mark.asyncio
async def test_post_failure_cache_commit_cannot_explain_earlier_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-M2: delayed journalling uses the AgentEndEvent observation time."""
    clock = {"now_ms": NOW_MS}
    monkeypatch.setattr(
        "local_operator.session.session.time.time", lambda: clock["now_ms"] / 1000.0
    )
    email = "synthetic@example.invalid"
    rig = _CachedRig(
        tmp_path,
        "anthropic",
        [{"type": "oauth", "access": "synthetic", "refresh": "synthetic-r", "email": email}],
    )
    session: Any = None
    try:
        key = rig.key("anthropic")
        reset = NOW_MS + 3_600_000
        rig.seed(
            "anthropic",
            [
                _window(
                    "anthropic",
                    identity=email,
                    fraction=0.25,
                    fetched_at=NOW_MS - 1_000,
                    resets_at_ms=reset,
                )
            ],
        )
        error = ProviderError(429, "quota exceeded", retryable=False)
        session = make_session(
            tmp_path,
            _BillingWalk(error, provider="anthropic", model_id="claude-synthetic"),
            model=MODEL,
        )
        attach_auth_dispose(session, rig.store)

        async def no_recovery(error: str) -> bool:
            return False

        async def commit_after_failure(error: str) -> None:
            clock["now_ms"] = NOW_MS + 5_000
            rig.writer.set(
                key,
                "anthropic",
                [
                    _window(
                        "anthropic",
                        identity=email,
                        fraction=1.0,
                        fetched_at=clock["now_ms"],
                        resets_at_ms=reset,
                    )
                ],
                expires_at_ms=NOW_MS + USAGE_REPORT_TTL_MS,
            )
            clock["now_ms"] = NOW_MS + 20_000

        monkeypatch.setattr(session, "_recover_if_request_too_large", no_recovery)
        monkeypatch.setattr(session, "_degrade_if_image_rejected", commit_after_failure)
        await session.prompt("synthetic delayed quota failure")
        details = _incident_details(tmp_path)
        latest = rig.writer.get(key, include_expired=True)

        assert latest is not None and latest[0].fetched_at == NOW_MS + 5_000
        assert clock["now_ms"] == NOW_MS + 20_000
        assert "anthropic/claude-synthetic" in details["text"]
        assert "provider_limit" not in details
    finally:
        if session is not None:
            await session.dispose()
        rig.close()


@pytest.mark.asyncio
async def test_resetless_mixed_windows_omit_subscription_metadata(tmp_path: Path) -> None:
    """R1-M3: a rolling row cannot lend a reset-less spent cap a subscription."""
    email = "synthetic@example.invalid"
    report = UsageReport(
        provider="anthropic",
        fetched_at=NOW_MS - 1_000,
        identity=email,
        limits=[
            UsageLimit(
                id="anthropic:lifetime-cap",
                label="Lifetime cap",
                amount=UsageAmount(used=100.0, limit=100.0, used_fraction=1.0),
                window="lifetime",
                resets_at_ms=None,
                shared=True,
            ),
            UsageLimit(
                id="anthropic:rolling",
                label="5 hour",
                amount=UsageAmount(used=25.0, limit=100.0, used_fraction=0.25),
                window="5 hour",
                resets_at_ms=NOW_MS + 3_600_000,
                shared=True,
            ),
        ],
    )
    from local_operator.providers.quota_notice import evaluate_quota_notice

    verdict = evaluate_quota_notice(
        provider="anthropic",
        model="claude-synthetic",
        reports=[report],
        expected_identities=[email],
        now_ms=NOW_MS,
    )
    assert (verdict.state, verdict.kind, verdict.resets_at_ms) == (
        "limit_reached",
        "subscription",
        None,
    )

    rig = _CachedRig(
        tmp_path,
        "anthropic",
        [{"type": "oauth", "access": "synthetic", "refresh": "synthetic-r", "email": email}],
    )
    try:
        rig.seed("anthropic", [report])
        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="anthropic",
            model="claude-synthetic",
            auth_store=rig.store,
        )
        assert "provider_limit" not in details
    finally:
        rig.close()


@pytest.mark.asyncio
async def test_unverified_radient_evidence_is_not_emitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    facts = rr.RecoveryFacts(
        signed_in=True, verification=rr.VerificationFacts(signup_grant="pending")
    )

    def cached_facts(provider: str, **kwargs: Any) -> rr.RecoveryFacts:
        return facts

    monkeypatch.setattr(
        "local_operator.providers.quota_evidence.cached_radient_facts", cached_facts
    )
    email = "synthetic@example.invalid"
    rig = _CachedRig(
        tmp_path,
        "radient",
        [{"type": "oauth", "access": "synthetic", "refresh": "synthetic-r", "email": email}],
    )
    try:
        rig.seed(
            "radient",
            [_balance("radient", identity=email, remaining=0.0, fetched_at=NOW_MS - 1_000)],
        )
        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="radient",
            model="auto",
            auth_store=rig.store,
        )
        assert "provider_limit" not in details
    finally:
        rig.close()


@pytest.mark.asyncio
async def test_direct_journal_samples_observation_before_any_await(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = {"now_ms": NOW_MS}
    monkeypatch.setattr(
        "local_operator.session.session.time.time", lambda: clock["now_ms"] / 1000.0
    )

    async def delayed_remedy() -> str:
        clock["now_ms"] = NOW_MS + 5_000
        return ""

    monkeypatch.setattr(rr, "usage_limit_recovery_line", delayed_remedy)
    model = MODEL.model_copy(update={"provider": "radient", "model_id": "auto"})
    session = make_session(tmp_path, ScriptedStream([]), model=model)
    try:
        await session.journal_incident(
            "out of credits (HTTP 402): insufficient credits",
            provider="radient",
            model="auto",
        )
        details = _incident_details(tmp_path)
    finally:
        await session.dispose()

    assert clock["now_ms"] == NOW_MS + 5_000
    assert details["provider_limit"]["observed_at_ms"] == NOW_MS
    assert details["provider_limit"]["evidence_at_ms"] == NOW_MS


def test_side_effect_guards_are_armed(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator.providers import meta_muse_credentials
    from local_operator.secrets import client as secret_client

    calls = _side_effect_guards(monkeypatch)
    with pytest.raises(AssertionError, match="socket.create_connection"):
        socket.create_connection(("synthetic.invalid", 9))
    with pytest.raises(AssertionError, match="secret.muse_read_key"):
        meta_muse_credentials.read_key({}, None)
    with pytest.raises(AssertionError, match="secret.ensure_broker"):
        secret_client.ensure_broker()
    client = httpx.Client()
    try:
        with pytest.raises(AssertionError, match="http.send"):
            client.send(httpx.Request("GET", "http://synthetic.invalid"))
    finally:
        client.close()
    assert calls == [
        "socket.create_connection",
        "secret.muse_read_key",
        "secret.ensure_broker",
        "http.send",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "blank",
        "whitespace",
        "duplicate-report",
        "unexpected-report",
        "missing-report",
        "extra-report",
        "duplicate-expected",
    ],
)
async def test_cached_identity_mapping_must_be_exact_before_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, case: str
) -> None:
    email_a = "a@example.invalid"
    email_b = "b@example.invalid"
    rig = _CachedRig(
        tmp_path,
        "anthropic",
        [
            {"type": "oauth", "access": "synthetic-a", "refresh": "r-a", "email": email_a},
            {"type": "oauth", "access": "synthetic-b", "refresh": "r-b", "email": email_b},
        ],
    )

    def report(identity: str | None) -> UsageReport:
        return _window(
            "anthropic",
            identity=identity,
            fraction=1.0,
            fetched_at=NOW_MS - 1_000,
            resets_at_ms=NOW_MS + 3_600_000,
        )

    a, b, unexpected = report(email_a), report(email_b), report("unexpected@example.invalid")
    reports = {
        "blank": [report(None), b],
        "whitespace": [report("   "), b],
        "duplicate-report": [a, a],
        "unexpected-report": [a, unexpected],
        "missing-report": [a],
        "extra-report": [a, b, unexpected],
        "duplicate-expected": [a, b],
    }[case]
    try:
        rig.seed("anthropic", reports)
        evaluate_calls: list[Any] = []
        model_calls: list[Any] = []
        real_evaluate = qe.evaluate_quota_notice
        real_model_entry = qe.quota_model_entry

        def evaluate_spy(*args: Any, **kwargs: Any) -> Any:
            evaluate_calls.append(kwargs)
            return real_evaluate(*args, **kwargs)

        def model_spy(*args: Any, **kwargs: Any) -> Any:
            model_calls.append(kwargs)
            return real_model_entry(*args, **kwargs)

        def setup(scoped: pytest.MonkeyPatch) -> None:
            scoped.setattr(qe, "evaluate_quota_notice", evaluate_spy)
            scoped.setattr(qe, "quota_model_entry", model_spy)
            if case == "duplicate-expected":
                real_expected = ProviderController.expected_oauth_identities

                def expected_spy(controller: ProviderController, provider: str) -> list[str]:
                    values = real_expected(controller, provider)
                    return [values[0], values[0]] if controller._strict_reads else values

                scoped.setattr(ProviderController, "expected_oauth_identities", expected_spy)

        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="anthropic",
            model="claude-synthetic",
            auth_store=rig.store,
            evidence_monkeypatch=monkeypatch,
            evidence_setup=setup,
        )

        assert "provider_limit" not in details
        assert evaluate_calls == [] and model_calls == []
    finally:
        rig.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("incident_provider", "payload_provider"),
    [
        pytest.param("anthropic", "meta-muse", id="passive-muse"),
        pytest.param("anthropic", "google-ai-ultra", id="passive-google"),
        pytest.param("anthropic", "deepseek", id="nonpassive-mismatch"),
        pytest.param("anthropic", "", id="blank"),
        pytest.param("anthropic", "   ", id="whitespace"),
        pytest.param("anthropic", None, id="null"),
        pytest.param("anthropic", 123, id="malformed"),
        pytest.param("anthropic", "unknown-provider", id="unknown"),
        pytest.param("anthropic", "xai-oauth", id="alias-confused"),
    ],
)
async def test_cached_payload_provider_must_match_incident_before_identities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    incident_provider: str,
    payload_provider: Any,
) -> None:
    email_a = "a@example.invalid"
    email_b = "b@example.invalid"
    rig = _CachedRig(
        tmp_path,
        incident_provider,
        [
            {"type": "oauth", "access": "synthetic-a", "refresh": "r-a", "email": email_a},
            {"type": "oauth", "access": "synthetic-b", "refresh": "r-b", "email": email_b},
        ],
    )
    try:
        # _CachedRig.seed calls UsageCacheStore.set; payloads are never SQL-edited.
        rig.seed(
            incident_provider,
            [
                _window(
                    payload_provider,
                    identity=email_a,
                    fraction=1.0,
                    fetched_at=NOW_MS - 1_000,
                    resets_at_ms=NOW_MS + 3_600_000,
                ),
                _window(
                    payload_provider,
                    identity=email_b,
                    fraction=1.0,
                    fetched_at=NOW_MS - 1_000,
                    resets_at_ms=NOW_MS + 3_600_000,
                ),
            ],
        )
        expected_calls: list[str] = []
        evaluate_calls: list[Any] = []
        model_calls: list[Any] = []
        observed: dict[str, list[str]] = {}
        real_expected = ProviderController.expected_oauth_identities
        real_evaluate = qe.evaluate_quota_notice
        real_model_entry = qe.quota_model_entry

        def setup(scoped: pytest.MonkeyPatch) -> None:
            def expected_spy(controller: ProviderController, provider: str) -> list[str]:
                expected_calls.append(provider)
                return real_expected(controller, provider)

            def evaluate_spy(*args: Any, **kwargs: Any) -> Any:
                evaluate_calls.append(kwargs)
                return real_evaluate(*args, **kwargs)

            def model_spy(*args: Any, **kwargs: Any) -> Any:
                model_calls.append(kwargs)
                return real_model_entry(*args, **kwargs)

            scoped.setattr(ProviderController, "expected_oauth_identities", expected_spy)
            scoped.setattr(qe, "evaluate_quota_notice", evaluate_spy)
            scoped.setattr(qe, "quota_model_entry", model_spy)
            observed["side_effects"] = _side_effect_guards(scoped)

        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider=incident_provider,
            model="claude-synthetic",
            auth_store=rig.store,
            evidence_monkeypatch=monkeypatch,
            evidence_setup=setup,
        )

        assert "provider_limit" not in details
        assert expected_calls == []
        assert evaluate_calls == [] and model_calls == []
        assert observed["side_effects"] == []
    finally:
        rig.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("incident_provider", "payload_provider"),
    [
        pytest.param("anthropic", "anthropic-key", id="base-incident-alias-payload"),
    ],
)
async def test_cached_same_storage_alias_provider_remains_valid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    incident_provider: str,
    payload_provider: str,
) -> None:
    email = "a@example.invalid"
    rig = _CachedRig(
        tmp_path,
        incident_provider,
        [{"type": "oauth", "access": "synthetic-a", "refresh": "r-a", "email": email}],
    )
    try:
        rig.seed(
            incident_provider,
            [
                _window(
                    payload_provider,
                    identity=email,
                    fraction=1.0,
                    fetched_at=NOW_MS - 1_000,
                    resets_at_ms=NOW_MS + 3_600_000,
                )
            ],
        )
        observed: dict[str, list[str]] = {}

        def setup(scoped: pytest.MonkeyPatch) -> None:
            observed["side_effects"] = _side_effect_guards(scoped)

        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider=incident_provider,
            model="claude-synthetic",
            auth_store=rig.store,
            evidence_monkeypatch=monkeypatch,
            evidence_setup=setup,
        )

        assert details["provider_limit"] == {
            "version": 1,
            "provider": incident_provider,
            "model_id": "claude-synthetic",
            "brand": "Anthropic",
            "state": "limit_reached",
            "kind": "subscription",
            "resets_at_ms": NOW_MS + 3_600_000,
            "observed_at_ms": NOW_MS,
            "evidence_at_ms": NOW_MS - 1_000,
            "source": "cached",
        }
        assert observed["side_effects"] == []
    finally:
        rig.close()


def _inventory_spy(
    monkeypatch: pytest.MonkeyPatch,
    store: AuthStore,
    *,
    only: list[Any] | None = None,
) -> tuple[list[str | None], list[str]]:
    """Record account-read scope while preserving real authoritative IDs."""
    reads: list[str | None] = []
    guards: list[str] = []
    real_list = store.list_credentials
    real_current_ids = store.current_credential_ids

    def list_spy(provider: str | None = None, include_disabled: bool = False) -> list[Any]:
        reads.append(provider)
        if only is not None:
            return list(only)
        return real_list(provider, include_disabled=include_disabled)

    def current_ids_spy(provider: str) -> frozenset[int] | None:
        guards.append(provider)
        return real_current_ids(provider)

    monkeypatch.setattr(store, "list_credentials", list_spy)
    monkeypatch.setattr(store, "current_credential_ids", current_ids_spy)
    return reads, guards


def _side_effect_guards(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fail any network, secret, broker, fetch, or write attempted by evidence."""
    from local_operator.providers import (
        google_ai_ultra_credentials,
        meta_muse_credentials,
    )
    from local_operator.providers import registry as provider_registry
    from local_operator.secrets import client as secret_client

    calls: list[str] = []

    def guard(name: str) -> Any:
        def forbidden(*args: Any, **kwargs: Any) -> None:
            calls.append(name)
            raise AssertionError(f"forbidden evidence side effect: {name}")

        return forbidden

    monkeypatch.setattr(socket.socket, "connect", guard("socket.connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", guard("socket.connect_ex"))
    monkeypatch.setattr(socket, "create_connection", guard("socket.create_connection"))
    monkeypatch.setattr(httpx.Client, "send", guard("http.send"))
    monkeypatch.setattr(httpx.AsyncClient, "send", guard("http.async_send"))
    monkeypatch.setattr(secret_client, "ensure_broker", guard("secret.ensure_broker"))
    monkeypatch.setattr(provider_registry, "provider_secret_value", guard("secret.provider_value"))
    monkeypatch.setattr(meta_muse_credentials, "read_key", guard("secret.muse_read_key"))
    monkeypatch.setattr(google_ai_ultra_credentials, "load_key", guard("secret.google_load_key"))
    monkeypatch.setattr(ProviderController, "fetch_usage", guard("provider.fetch_usage"))
    monkeypatch.setattr(UsageCacheStore, "set", guard("usage.set"))
    monkeypatch.setattr(UsageCacheStore, "invalidate", guard("usage.invalidate"))
    monkeypatch.setattr(UsageCacheStore, "try_lease", guard("usage.try_lease"))
    monkeypatch.setattr(AuthStore, "upsert_credential", guard("auth.upsert"))
    monkeypatch.setattr(AuthStore, "_update_payload", guard("auth.update_payload"))
    monkeypatch.setattr(AuthStore, "record_muse_usage", guard("auth.record_muse"))
    monkeypatch.setattr(AuthStore, "record_google_ai_ultra_outcome", guard("auth.record_google"))

    real_oauth_key_fn = AuthStore._oauth_key_fn

    def oauth_key_spy(store: AuthStore, provider: str) -> Any:
        calls.append("secret.oauth_key_factory")
        return real_oauth_key_fn(store, provider)

    monkeypatch.setattr(AuthStore, "_oauth_key_fn", oauth_key_spy)
    return calls


def _strict_construction_spy(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record strict producer resources without changing their behavior."""
    calls: list[str] = []
    real_controller_init = ProviderController.__init__
    real_cache_init = UsageCacheStore.__init__

    def controller_init(controller: ProviderController, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("strict_reads"):
            calls.append("controller")
        real_controller_init(controller, *args, **kwargs)

    def cache_init(cache: UsageCacheStore, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("read_only") and kwargs.get("wal_aware"):
            calls.append("cache")
        real_cache_init(cache, *args, **kwargs)

    monkeypatch.setattr(ProviderController, "__init__", controller_init)
    monkeypatch.setattr(UsageCacheStore, "__init__", cache_init)
    return calls


def _passive_evidence_observer(
    store: AuthStore, *, only: list[Any] | None = None
) -> tuple[Callable[[pytest.MonkeyPatch], None], dict[str, Any]]:
    observed: dict[str, Any] = {}

    def setup(scoped: pytest.MonkeyPatch) -> None:
        reads, guards = _inventory_spy(scoped, store, only=only)
        observed.update(
            reads=reads,
            guards=guards,
            side_effects=_side_effect_guards(scoped),
            constructions=_strict_construction_spy(scoped),
        )

    return setup, observed


def _seed_muse_account(store: AuthStore, subject: str, used_percent: int) -> Any:
    row = store.upsert_credential(
        "meta-muse",
        {
            "type": "oauth",
            "access": f"LLM|{1234 if subject == 'A' else 5678}|fixture_subscription_key_{subject}",
            "email": f"{subject}@example.invalid",
        },
    )
    access = OAuthAccess(access_token="synthetic", credential_id=row.id, raw=row.data, kind="oauth")
    observed = {
        "observedAtMs": NOW_MS - 1_000,
        "source": "responses",
        "window": {
            "usedPercent": used_percent,
            "windowDurationMins": 300,
            "resetsAtMs": NOW_MS + 3_600_000,
        },
        "weekly": {
            "usedPercent": used_percent,
            "resetsAtMs": NOW_MS + 7_200_000,
        },
    }
    assert store.record_muse_usage(access, observed)
    return row


def _seed_google_account(store: AuthStore, subject: str, *, depleted: bool) -> Any:
    key = ec.generate_private_key(ec.SECP256R1())
    row = store.upsert_credential(
        "google-ai-ultra",
        {
            "type": "oauth",
            "account_id": subject,
            "email": f"{subject}@example.invalid",
            "client_id": "isolated-fixture.apps.googleusercontent.com",
            "access": f"synthetic-access-{subject}",
            "refresh": f"synthetic-refresh-{subject}",
            "expires": NOW_MS + 900_000,
            "dpop_private": format(key.private_numbers().private_value, "064x"),
        },
    )
    access = OAuthAccess(access_token="synthetic", credential_id=row.id, raw=row.data, kind="oauth")
    if depleted:
        assert store.record_google_ai_ultra_outcome(
            access,
            "exhausted",
            sent_at_ms=NOW_MS - 1_000,
            retry_after_ms=3_600_000,
        )
    else:
        # A served sibling has no exhaustion observation. Its passive projection
        # is deliberately unknown/neutral, which must still poison a partial set.
        assert store.record_google_ai_ultra_outcome(access, "served", sent_at_ms=NOW_MS - 1_000)
    return row


@pytest.mark.asyncio
async def test_muse_partial_passive_inventory_cannot_emit_subscription_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _CachedRig(tmp_path, "meta-muse", [])
    try:
        _seed_muse_account(rig.store, "A", 25)
        depleted = _seed_muse_account(rig.store, "B", 100)
        visible = [row for row in rig.store.list_credentials("meta-muse") if row.id == depleted.id]
        setup, observed = _passive_evidence_observer(rig.store, only=visible)

        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="meta-muse",
            model="muse-wonder-1.0",
            auth_store=rig.store,
            evidence_monkeypatch=monkeypatch,
            evidence_setup=setup,
        )

        assert "provider_limit" not in details
        assert observed["reads"] == [] and observed["guards"] == []
        assert observed["constructions"] == [] and observed["side_effects"] == []
    finally:
        rig.close()


@pytest.mark.asyncio
async def test_muse_complete_passive_inventory_omits_before_account_or_secret_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _CachedRig(tmp_path, "meta-muse", [])
    try:
        _seed_muse_account(rig.store, "A", 100)
        _seed_muse_account(rig.store, "B", 100)
        setup, observed = _passive_evidence_observer(rig.store)

        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="meta-muse",
            model="muse-wonder-1.0",
            auth_store=rig.store,
            evidence_monkeypatch=monkeypatch,
            evidence_setup=setup,
        )

        assert "provider_limit" not in details
        assert observed["side_effects"] == []
        assert observed["constructions"] == []
        assert observed["reads"] == [] and observed["guards"] == []
    finally:
        rig.close()


@pytest.mark.asyncio
async def test_google_partial_passive_inventory_cannot_emit_subscription_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _CachedRig(tmp_path, "google-ai-ultra", [])
    try:
        _seed_google_account(rig.store, "A", depleted=False)
        depleted = _seed_google_account(rig.store, "B", depleted=True)
        visible = [
            row for row in rig.store.list_credentials("google-ai-ultra") if row.id == depleted.id
        ]
        setup, observed = _passive_evidence_observer(rig.store, only=visible)

        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="google-ai-ultra",
            model="gemini-4-hydrogen",
            auth_store=rig.store,
            evidence_monkeypatch=monkeypatch,
            evidence_setup=setup,
        )

        assert "provider_limit" not in details
        assert observed["reads"] == [] and observed["guards"] == []
        assert observed["constructions"] == [] and observed["side_effects"] == []
    finally:
        rig.close()


@pytest.mark.asyncio
async def test_google_complete_passive_inventory_omits_before_account_or_secret_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _CachedRig(tmp_path, "google-ai-ultra", [])
    try:
        _seed_google_account(rig.store, "A", depleted=True)
        _seed_google_account(rig.store, "B", depleted=True)
        setup, observed = _passive_evidence_observer(rig.store)

        details = await _journal(
            tmp_path,
            "429 quota exceeded",
            provider="google-ai-ultra",
            model="gemini-4-hydrogen",
            auth_store=rig.store,
            evidence_monkeypatch=monkeypatch,
            evidence_setup=setup,
        )

        assert "provider_limit" not in details
        assert observed["reads"] == [] and observed["guards"] == []
        assert observed["constructions"] == [] and observed["side_effects"] == []
    finally:
        rig.close()
