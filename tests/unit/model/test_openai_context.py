"""Route-local context defaults and ceilings must survive the runtime pipeline."""

import dataclasses

import pytest

from local_operator.compaction.thresholds import (
    CompactionSettings,
    resolve_threshold_tokens,
)
from local_operator.harness.types import ModelSpec, StreamEndEvent, StreamModelEvent
from local_operator.model import configure, discovery
from local_operator.model.registry import ModelInfo
from local_operator.providers.auth_store import AuthStore, OAuthAccess
from local_operator.providers.failover import stream_with_failover
from local_operator.tui.widgets.model_picker import ModelPicker, ModelRow
from local_operator.tui.widgets.status_line import context_spelling
from tests.unit.providers.test_failover import FakeAuth, _FnClient


@pytest.fixture(autouse=True)
def isolated_metadata(monkeypatch):
    configure.invalidate_model_info_cache()
    monkeypatch.setattr(configure, "_from_price_catalogue", lambda p, m, info, **kw: info)
    monkeypatch.setattr(configure, "_from_aggregator_catalogue", lambda p, m, info, **kw: info)
    yield
    configure.invalidate_model_info_cache()


@pytest.mark.parametrize(
    "maximum,active",
    [(872000, 872000), (272000, 272000), (None, 272000), (-1, 272000), (True, 272000)],
)
def test_codex_default_max_round_trip(maximum, active):
    row = discovery._row_from_openai_codex_entry(
        {
            "slug": "gpt-6-astra",
            "context_window": 272000,
            "max_context_window": maximum,
        }
    )
    assert row is not None
    assert row.context_window == active
    assert row.default_context_window == 272000
    payload = {
        "capture": discovery.listing_capture_version("openai"),
        "models": [dataclasses.asdict(row)],
    }
    assert discovery._rows_from_payload(payload, discovery.listing_capture_version("openai")) == [
        row
    ]
    info = ModelInfo(id=row.id, name=row.id, description="public", context_window=1050000)
    merged = discovery._merge_one(row, info)
    assert merged.context_window == active
    assert merged.max_context_window == row.max_context_window
    assert merged.default_context_window == 272000


def catalogue(monkeypatch):
    calls = []

    def available(provider, **kwargs):
        calls.append((kwargs["is_oauth"], kwargs["account_id"]))
        maximum = 872000 if kwargs["account_id"] == "account-a" else 400000
        return [
            discovery.DiscoveredModel(
                id="gpt-5.6-sol",
                context_window=maximum,
                default_context_window=272000,
                max_context_window=maximum,
            )
        ], "ok"

    monkeypatch.setattr(discovery, "available_models", available)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "effort", "route", "wire_id", "wire_effort"),
    [
        ("", None, "subscription", "gpt-6.3-astra", "high"),
        ("", "low", "subscription", "gpt-6.3-astra", "low"),
        ("", None, "late-oauth", "gpt-6.3-astra", "high"),
        ("", None, "key-override", "gpt-6.2-sol", None),
        ("", "high", "key-override", "gpt-6.2-sol", "high"),
        ("gpt-6.3-astra", None, "subscription", "gpt-6.3-astra", "high"),
        ("gpt-6.3-astra", None, "key-override", "gpt-6.3-astra", None),
        ("gpt-6.2-sol", None, "subscription", "gpt-6.2-sol", None),
    ],
)
async def test_openai_subscription_effort_follows_the_wire_route(
    tmp_path, monkeypatch, model, effort, route, wire_id, wire_effort
):
    import json

    import httpx

    from local_operator.harness.types import ChatRequest, Message
    from local_operator.providers.clients import CODEX_RESPONSES_URL, client_for_spec

    catalogue(monkeypatch)
    seen = []

    def handler(request):
        seen.append((str(request.url), json.loads(request.content)))
        return httpx.Response(
            200,
            content=b'data: {"type":"response.output_text.delta","delta":"ok"}\n\n'
            b'data: {"type":"response.completed","response":{"output":[]}}\n\n',
            headers={"content-type": "text/event-stream"},
        )

    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    oauth = {"type": "oauth", "access": "synthetic", "org_id": "account-a"}
    try:
        if route != "late-oauth":
            store.upsert_credential("openai", oauth)
        spec = configure.configure_model(
            "openai", model, config_dir=tmp_path, reasoning_effort=effort
        ).spec
        if route == "late-oauth":
            store.upsert_credential("openai", oauth)
        elif route == "key-override":
            store.set_runtime_api_key("openai", "synthetic-key")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            async for _ in stream_with_failover(
                ChatRequest(model=spec, messages=[Message.user("hello")]),
                store,
                None,
                lambda target: client_for_spec(target, http_client=http),
                session_id="synthetic-openai-default",
            ):
                pass
    finally:
        store.close()
    [(url, body)] = seen
    assert (url == CODEX_RESPONSES_URL) is (route != "key-override")
    assert body["model"] == wire_id
    assert body.get("reasoning", {}).get("effort") == wire_effort
    if route != "late-oauth" and spec.model_id == "gpt-6.3-astra":
        assert spec.reasoning_default_effort == "high"
        assert spec.reasoning_effort == (effort or "high")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dial", "route", "expected"),
    [
        ("high", "blocked", [("gpt-6.2-sol", "high", "priority")]),
        ("low", "blocked", [("gpt-6.2-sol", "low", "priority")]),
        ("auto", "blocked", [("gpt-6.2-sol", None, "priority")]),
        (None, "refused", [("gpt-6.2-sol", None, "priority"), ("gpt-6.2-sol", None, None)]),
        ("high", "retry", [("gpt-6.3-astra", "high", None), ("gpt-5.5", "high", None)]),
        ("low", "retry", [("gpt-6.3-astra", "low", None), ("gpt-5.5", "low", None)]),
        ("auto", "retry", [("gpt-6.3-astra", "high", None), ("gpt-5.5", None, None)]),
        (None, "retry", [("gpt-6.3-astra", "high", None), ("gpt-5.5", None, None)]),
    ],
)
async def test_live_subscription_dials_survive_only_when_chosen(
    tmp_path, monkeypatch, dial, route, expected
):
    """Drive the live controls, not configure_model's separate launch-time choice."""
    import asyncio
    import json

    import httpx

    from local_operator.session.frontend_state import SlashResult
    from local_operator.session.runtime.serving import ServingSessionHandle
    from tests.unit.session.test_active_route import _session

    catalogue(monkeypatch)
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(
            (body["model"], body.get("reasoning", {}).get("effort"), body.get("service_tier"))
        )
        if len(seen) == 1 and route == "retry":
            return httpx.Response(
                503, json={"error": {"message": "Service temporarily unavailable"}}
            )
        if len(seen) == 1 and route == "refused":
            return httpx.Response(400, json={"error": {"message": "Unsupported service_tier"}})
        return httpx.Response(
            200,
            content=b'data: {"type":"response.output_text.delta","delta":"ok"}\n\n'
            b'data: {"type":"response.completed","response":{"output":[]}}\n\n',
            headers={"content-type": "text/event-stream"},
        )

    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        oauth = store.upsert_credential(
            "openai", {"type": "oauth", "access": "synthetic", "org_id": "account-a"}
        )
        spec = configure.configure_model("openai", "", config_dir=tmp_path).spec
        assert spec.reasoning_effort == "high" and spec.reasoning_effort_model_only
        chains = {"default": ["openai/gpt-5.5"]} if route == "retry" else {}
        settings = {"retry": {"maxRetries": 0, "fallbackChains": chains}}
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            stream = configure.create_stream_fn(
                store, settings, session_id="live-dials", http_client=http
            )
            session = _session(
                tmp_path, stream, model=spec, session_id="live-dials", cwd=str(tmp_path)
            )
            handle = ServingSessionHandle(
                session,
                asyncio.get_running_loop(),
                cwd=str(tmp_path),
                config_dir=tmp_path,
                install_gates=False,
            )
            try:
                if dial:
                    await handle.set_effort("high" if dial == "auto" else dial)
                if dial == "auto":
                    # The TUI withdraws by restoring the seed, even if the rung didn't move.
                    session.set_model(session.model, effort_choice=None)
                if route != "retry":
                    handle._fast_slash(session, "on", SlashResult)
                    assert session.model.fast_mode
                    store.upsert_credential("openai", {"type": "api_key", "key": "synthetic-key"})
                    store.block_credential(oauth.id, "openai")
                await session.prompt("List two colors.")
            finally:
                await handle.dispose()
                await stream.close()
    finally:
        store.close()
    assert seen == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("oauth", "configured", "expected"),
    [(True, "", "high"), (True, "low", "low"), (False, "", None)],
)
async def test_pinned_astra_draft_uses_local_subscription_evidence(
    tmp_path, monkeypatch, oauth, configured, expected
):
    from local_operator.config import ConfigManager
    from local_operator.session.cold_model import (
        configured_base_model,
        synthesise_cold_state,
    )

    catalogue(monkeypatch)
    config = ConfigManager(config_dir=tmp_path)
    config.set_config_value("hosting", "openai")
    config.set_config_value("model_name", "gpt-6.3-astra")
    if configured:
        config.set_config_value("model_effort", configured)
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        if oauth:
            store.upsert_credential("openai", {"type": "oauth", "access": "synthetic"})
        else:
            store.upsert_credential("openai", {"type": "api_key", "key": "synthetic-key"})
        # The frontend frame deliberately excludes internal carry provenance.
        # Check it on the base used to resolve a saved model, before projection.
        base = configured_base_model(tmp_path)
        assert base.reasoning_effort_model_only is (oauth and not configured)
        state = await synthesise_cold_state(config_dir=tmp_path, session_id="", cwd=str(tmp_path))
    finally:
        store.close()
    spec = state.selected_model
    assert spec is not None and spec.model_id == "gpt-6.3-astra" and not spec.auth_route_default
    assert spec.reasoning_effort == expected
    assert spec.reasoning_default_effort == ("high" if oauth else None)
    assert "reasoning_effort_model_only" not in spec.model_dump()


def test_complete_public_registry_does_not_bypass_account_catalogue(monkeypatch):
    calls = catalogue(monkeypatch)
    spec = ModelSpec(provider="openai", model_id="gpt-5.6-sol", context_window=1050000)
    a = OAuthAccess("secret-a", 1, account_id="account-a")
    b = OAuthAccess("secret-b", 2, account_id="account-b")
    first = configure.context_spec_for_access(spec, a, {})
    second = configure.context_spec_for_access(spec, b, {})
    refreshed = configure.context_spec_for_access(
        spec, dataclasses.replace(a, access_token="new-secret"), {}
    )
    assert (first.context_window, second.context_window, refreshed.context_window) == (
        872000,
        400000,
        872000,
    )
    assert calls == [(True, "account-a"), (True, "account-b")]
    default = configure.context_spec_for_access(
        spec, a, {"providers": {"openai": {"use_max_context_window": False}}}
    )
    assert default.context_window == 272000
    assert default.max_context_window == 872000
    public = configure.context_spec_for_access(first, OAuthAccess("api", 3, kind="api_key"), {})
    assert public.context_window == 1050000
    assert public.default_context_window is None
    assert public.max_context_window is None
    assert (
        resolve_threshold_tokens(
            first.context_window, CompactionSettings(threshold_percent=0.8, threshold_tokens=400000)
        )
        == 400000
    )
    assert context_spelling(300000, first.context_window) == "34.4%/872k"
    assert context_spelling(900000, first.context_window).startswith("103.2%")


def test_oauth_offline_never_adopts_public_ceiling(monkeypatch):
    monkeypatch.setattr(
        discovery,
        "available_models",
        lambda *args, **kw: (
            [discovery.DiscoveredModel(id="gpt-5.6-sol", context_window=1050000)],
            "static",
        ),
    )
    spec = ModelSpec(provider="openai", model_id="gpt-5.6-sol", context_window=1050000)
    actual = configure.context_spec_for_access(
        spec, OAuthAccess("secret", 1, account_id="offline"), {}
    )
    assert actual.context_window == configure.UNKNOWN_CONTEXT_WINDOW
    assert actual.max_context_window is None


@pytest.mark.parametrize(
    "settings,expected",
    [
        (None, True),
        ({}, True),
        ({"providers": {"openai": {"use_max_context_window": False}}}, False),
        ({"providers": {"openai": {"use_max_context_window": "false"}}}, True),
    ],
)
def test_max_context_consumer_default(settings, expected):
    assert configure._openai_use_max_context_window(settings) is expected


def test_picker_distinguishes_provider_default_and_active_max():
    picker = ModelPicker(lambda row: None)
    row = ModelRow(
        provider="openai",
        model_id="gpt-6-astra",
        context_window=872000,
        default_context_window=272000,
        max_context_window=872000,
    )
    assert picker._window(row) == "872k max · provider default 272k"
    assert picker._window(row, compact=True) == "872k max"
    default = dataclasses.replace(row, context_window=272000)
    assert picker._window(default) == "provider default 272k active · 872k max"
    assert picker._window(default, compact=True) == "272k active"
    assert picker._window(dataclasses.replace(row, default_context_window=872000)) == "872k"


@pytest.mark.asyncio
@pytest.mark.parametrize("replayable", [False, True])
async def test_same_model_account_rotation_publishes_each_active_spec(monkeypatch, replayable):
    from local_operator.providers.failover import ProviderError

    catalogue(monkeypatch)

    class Accounts(FakeAuth):
        async def get_oauth_access(self, provider, session_id=None, **kwargs):
            key = await self.get_api_key(provider, session_id)
            return OAuthAccess(key, 1, account_id=key) if key else None

    auth = Accounts({"openai": ["account-a", "account-b"]})
    seen = []

    async def stream(request, key, access):
        seen.append((access.account_id, request.model.context_window))
        if access.account_id == "account-a":
            raise ProviderError(403, "quota exhausted")
        yield StreamEndEvent(stop_reason="stop")

    from local_operator.harness.types import ChatRequest

    request = ChatRequest(
        model=ModelSpec(provider="openai", model_id="gpt-5.6-sol"), replayable=replayable
    )
    events = [
        event
        async for event in stream_with_failover(
            request, auth, {"retry": {"baseDelayMs": 1}}, lambda spec: _FnClient(stream)
        )
    ]
    assert seen == [("account-a", 872000), ("account-b", 400000)]
    assert [
        event.model.context_window for event in events if isinstance(event, StreamModelEvent)
    ] == [872000, 400000]


@pytest.mark.asyncio
async def test_session_adopts_request_metadata_without_changing_compaction(tmp_path):
    from local_operator.harness.types import ModelChangeEvent, StreamTextDelta
    from tests.unit.session.test_active_route import RoutedStream, _session

    before = ModelSpec(provider="openai", model_id="gpt-6-astra", context_window=272000)
    active = before.model_copy(
        update={
            "context_window": 872000,
            "default_context_window": 272000,
            "max_context_window": 872000,
        }
    )
    stream = RoutedStream(
        [
            [
                StreamModelEvent(model=active),
                StreamTextDelta(delta="ready"),
                StreamEndEvent(stop_reason="stop"),
            ]
        ]
    )
    session = _session(tmp_path, stream, model=before, has_ui=True)
    events = []
    session.subscribe(events.append)
    await session.prompt("Describe the active context.")
    assert session.effective_model.context_window == 872000
    assert session.effective_model.default_context_window == 272000
    assert [event.context_window for event in events if isinstance(event, ModelChangeEvent)] == [
        872000
    ]
    projected = session.frontend_state.effective_model
    assert projected is not None
    assert projected.context_window == 872000
    await session.dispose()


@pytest.mark.asyncio
async def test_cold_resume_does_not_restore_pre_maximum_window(tmp_path, monkeypatch):
    """PR #631's rule, restored: the ACCOUNT's current window governs the first frame.

    A restored reading's ``context_tokens`` were measured against the window the
    runtime had when it wrote them, and it is tempting to conclude that its
    denominator must travel with it. It must not, whenever this process resolved a
    budget of its own: the band's percentage predicts when the NEXT request
    overflows (``tui.app._context_window``), and the account's own maximum reaches
    this spec NOW through ``context_spec_for_access``. Adopting the checkpoint's
    window instead is how the first frame came to say ``110.3%/272k`` on a session
    the live frame calls ``34.4%/872k`` — and, in the opt-out direction,
    ``45.9%/872k`` on one the live frame calls ``147.1%/272k`` and paints in danger
    red (review round 2, blocker 1; design round 2, D1).

    The discrimination is ``_fresh_spec_states_a_budget``, on the VALUE rule the band
    itself applies (``usage_seed.denominator_window``): the fresh spec's window is
    one the band can divide by, so the model layer answered for this pair and the
    checkpoint's window is then the stale one. (The two provenance fields this
    docstring used to name are NOT the signal — 0 of the 120 shipped rows set them,
    so a pair whose resolution states its window on ``context_window`` alone read as
    "nothing answered" there; review round 3, blocker 1.) The populations where it
    did NOT answer are the ones that still adopt, and
    ``test_cold_resume_of_an_unresolved_account_keeps_the_restored_denominator``
    below pins that half.
    """
    from local_operator.config import ConfigManager
    from local_operator.providers import failover
    from local_operator.session.attached import AttachedSession
    from local_operator.session.frontend_state import (
        FrontendModelSpec,
        FrontendSessionState,
    )

    catalogue(monkeypatch)
    config = ConfigManager(config_dir=tmp_path)
    config.set_config_value("hosting", "openai")
    config.set_config_value("model_name", "gpt-5.6-sol")

    async def access(*args, **kwargs):
        assert kwargs["read_only"] is True
        return OAuthAccess("secret-a", 1, account_id="account-a")

    monkeypatch.setattr(failover, "_resolve_access_for_provider", access)
    remote = AttachedSession(config_dir=tmp_path, session_id="cold", takeover_factory=lambda: None)
    state = await remote._synthesise_cold_state(str(tmp_path))
    assert state.selected_model is not None
    assert state.selected_model.context_window == 872000
    durable = FrontendSessionState(
        session_id="cold",
        epoch="old",
        selected_model=FrontendModelSpec(
            provider="openai", model_id="gpt-5.6-sol", context_window=272000
        ),
    )
    assert remote._restored_model_specs(state, durable) == {}
    config.set_config_value("providers", {"openai": {"use_max_context_window": False}})
    state = await remote._synthesise_cold_state(str(tmp_path))
    assert state.selected_model is not None
    assert state.selected_model.context_window == 272000
    assert state.selected_model.max_context_window == 872000


def test_catalogue_current_entry_uses_serving_spec(tmp_path):
    from local_operator.providers.controller import ProviderController

    auth = AuthStore(tmp_path / "catalogue-auth.db")
    controller = ProviderController(auth)
    spec = ModelSpec(
        provider="openai",
        model_id="gpt-5.6-sol",
        context_window=872000,
        default_context_window=272000,
        max_context_window=872000,
    )
    entry = controller.entry_for("openai", "gpt-5.6-sol", spec=spec)
    assert entry is not None
    auth.close()
    assert entry.context_window == 872000
    assert entry.default_context_window == 272000
    assert entry.max_context_window == 872000


def test_missing_account_never_reads_public_api_cache(tmp_path, monkeypatch):
    from tests.unit.model.test_discovery import _Response, _StubClient

    discovery.available_models(
        "openai",
        api_key="api-key",
        cache_dir=tmp_path,
        client=_StubClient(
            [_Response(200, {"data": [{"id": "gpt-5.6-sol", "context_window": 1050000}]})]
        ),
    )
    rows, status = discovery.available_models(
        "openai", api_key="oauth", is_oauth=True, cache_dir=tmp_path, client=_StubClient([])
    )
    assert status == "static"
    assert all(row.context_window == 0 for row in rows)


def test_api_route_recovers_public_limit_after_unavailable_oauth(monkeypatch):
    monkeypatch.setattr(discovery, "available_models", lambda *args, **kwargs: ([], "static"))
    public = ModelSpec(provider="openai", model_id="gpt-5.6-sol", context_window=1050000)
    unknown = configure.context_spec_for_access(
        public, OAuthAccess("oauth", 1, account_id="missing"), {}
    )
    assert unknown.context_window == 128000
    assert unknown.default_context_window is None
    assert unknown.max_context_window is None
    restored = configure.context_spec_for_access(unknown, OAuthAccess("api", 2, kind="api_key"), {})
    assert restored.context_window == 1050000
    assert restored.context_metadata_resolved


@pytest.mark.asyncio
@pytest.mark.parametrize("access_kind", ["offline", "missing-account", "missing-auth"])
async def test_cold_resume_of_an_unresolved_account_keeps_the_restored_denominator(
    tmp_path, monkeypatch, access_kind
):
    """The half of the rule that still ADOPTS: the account answered nothing at all.

    ``context_spec_for_access`` writes ``UNKNOWN_CONTEXT_WINDOW`` (128k) TOGETHER
    WITH ``context_metadata_resolved: True`` whenever it could not resolve the
    account, so neither the flag nor the value can tell this population from a
    resolved 128k budget. What distinguishes it is that the placeholder is not a
    denominator at all — ``denominator_window`` refuses it, so this process
    resolved no budget of its own (``_fresh_spec_states_a_budget``) — and the
    checkpoint's window is then the only real denominator in the process, which a
    restored reading keeps.

    This is the reported defect's own population: without the adoption, the cold
    frame divides a restored reading by the 128k placeholder and paints
    ``224.6%/128k`` where the conversation holds 287,491 tokens against a 1M
    budget. The value refusal survives where it belongs — ``reading_window``
    still refuses the placeholder as a receipt's denominator, which is the STATE
    level of the same paint (see
    ``test_a_cold_openai_session_does_not_divide_by_the_placeholder_window``).
    """
    from local_operator.config import ConfigManager
    from local_operator.model.configure import UNKNOWN_CONTEXT_WINDOW
    from local_operator.providers import failover
    from local_operator.session.attached import AttachedSession
    from local_operator.session.frontend_state import (
        FrontendModelSpec,
        FrontendSessionState,
    )

    monkeypatch.setattr(discovery, "available_models", lambda *args, **kwargs: ([], "static"))
    config = ConfigManager(config_dir=tmp_path)
    config.set_config_value("hosting", "openai")
    config.set_config_value("model_name", "gpt-5.6-sol")

    async def resolve(*args, **kwargs):
        if access_kind == "missing-auth":
            return None
        return OAuthAccess("oauth", 1, account_id="account" if access_kind == "offline" else None)

    monkeypatch.setattr(failover, "_resolve_access_for_provider", resolve)
    remote = AttachedSession(config_dir=tmp_path, session_id="cold", takeover_factory=lambda: None)
    state = await remote._synthesise_cold_state(str(tmp_path))
    assert state.selected_model is not None
    assert (
        state.selected_model.context_window == UNKNOWN_CONTEXT_WINDOW
    ), "precondition: an unreachable account resolves to the placeholder, not to a budget"
    assert state.selected_model.context_metadata_resolved
    assert (
        state.selected_model.default_context_window is None
        and state.selected_model.max_context_window is None
    ), "precondition: the placeholder states no window this process could divide by"
    legacy = FrontendSessionState(
        session_id="cold",
        epoch="legacy",
        selected_model=FrontendModelSpec(
            provider="openai", model_id="gpt-5.6-sol", context_window=1050000
        ),
    )
    restored = remote._restored_model_specs(state, legacy)
    adopted = restored["selected_model"]
    assert adopted.context_window == 1050000, (
        "with no budget resolved here, the checkpoint's window is the only real "
        "denominator in the process"
    )
    assert (adopted.provider, adopted.model_id) == ("openai", "gpt-5.6-sol")
    assert (
        adopted.display_name == state.selected_model.display_name
    ), "only the window is adopted: the rest of the spec is this process's own resolution"
    # JSON snapshots must preserve provenance through attach/replay, including
    # the absence of positive provider limit metadata.
    round_tripped = FrontendSessionState.model_validate_json(state.model_dump_json())
    assert remote._restored_model_specs(round_tripped, legacy)["selected_model"].context_window == (
        1050000
    )


@pytest.mark.asyncio
async def test_cold_auth_lifetime_stays_on_one_worker(tmp_path, monkeypatch):
    import asyncio
    import threading

    from local_operator.config import ConfigManager
    from local_operator.providers import auth_store, failover
    from local_operator.session.attached import AttachedSession

    owners = []

    class ThreadCheckedAuth(AuthStore):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.owner = threading.get_ident()
            owners.append(self.owner)

        def close(self):
            assert threading.get_ident() == self.owner
            super().close()

    async def resolve(auth, *args, **kwargs):
        assert threading.get_ident() == auth.owner
        # This real SQLite read catches both event-loop and executor handoffs.
        auth.list_credentials("openai")
        await asyncio.sleep(0)
        return None

    monkeypatch.setattr(auth_store, "AuthStore", ThreadCheckedAuth)
    monkeypatch.setattr(failover, "_resolve_access_for_provider", resolve)
    config = ConfigManager(config_dir=tmp_path)
    config.set_config_value("hosting", "openai")
    config.set_config_value("model_name", "gpt-5.6-sol")
    barrier = threading.Barrier(4)
    await asyncio.gather(*(asyncio.to_thread(barrier.wait) for _ in range(4)))
    remote = AttachedSession(config_dir=tmp_path, session_id="cold", takeover_factory=lambda: None)
    state = await remote._synthesise_cold_state(str(tmp_path))
    assert state.selected_model is not None
    assert state.selected_model.context_metadata_resolved
    assert owners and owners[0] != threading.get_ident()


def test_wire_identity_wins_over_other_account_field(monkeypatch):
    catalogue(monkeypatch)
    spec = ModelSpec(provider="openai", model_id="gpt-5.6-sol")
    access = OAuthAccess("token", 1, account_id="account-b", org_id="account-a")
    assert configure.context_spec_for_access(spec, access, {}).context_window == 872000


@pytest.mark.asyncio
async def test_primary_recovery_keeps_new_context_metadata(tmp_path):
    from local_operator.harness.types import ModelChangeEvent
    from tests.unit.session.test_active_route import RoutedStream, _session

    primary = ModelSpec(provider="openai", model_id="gpt-6-astra", context_window=272000)
    session = _session(tmp_path, RoutedStream(), model=primary)
    session._active_fallback = ModelSpec(
        provider="anthropic", model_id="other", context_window=200000
    )
    await session._emit(
        ModelChangeEvent(
            provider="openai",
            model_id="gpt-6-astra",
            context_window=872000,
            default_context_window=272000,
            max_context_window=872000,
            context_metadata=True,
        )
    )
    await session._on_route_settled(None, "recovered")
    assert session.effective_model.context_window == 872000
    await session.dispose()


def test_child_stats_use_active_context_without_resolving_again():
    from local_operator.harness.types import Usage
    from local_operator.tui.widgets.subagent_panel import job_stats
    from tests.unit.tui.test_subagent_stats import Job

    child = Job(
        model_label="openai/gpt-6-astra", context_window=872000, usage=Usage(input_tokens=300000)
    )
    stats = job_stats(child)
    assert context_spelling(stats.context_tokens, stats.context_window) == "34.4%/872k"
