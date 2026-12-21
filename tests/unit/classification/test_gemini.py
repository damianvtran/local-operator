"""Production cascade, isolated logins and synthetic HTTP. No live credentials."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from local_operator.classification.gemini import MODEL
from local_operator.classification.recommend import (
    RecommendationRequest,
    build_questions,
)
from local_operator.classification.service import ClassificationService
from local_operator.classification.types import Question
from local_operator.classification.vendors import questions_payload
from local_operator.network.credentials.store import MeshAwareAuthStore
from local_operator.providers.auth_store import OAUTH_REFRESH_SKEW_MS, AuthStore
from tests.unit.classification.support import candidate, store_row

pytestmark = pytest.mark.asyncio
VERTEX = "aiplatform.googleapis.com"
STUDIO = "generativelanguage.googleapis.com"
RADIENT = "api.radienthq.com"
ROUTE = "X-Radient-Decision-Route"
TYPESAFE = "api.typesafe.ai"
CHECK = Question("action", "noul", "Change?", {"true": "Modify it", "false": "Just look"})
HINT = RecommendationRequest("find apple", None, [candidate("orchard")])
LOGIN = {"type": "api_key", "key": "synthetic-studio", "source": "login"}
CLOUD = {
    "type": "oauth",
    "project_id": "fixture-project",
    "location": "global",
    "access": "synthetic-vertex",
}


@pytest.fixture
def auth(bare_manager):
    local = AuthStore(bare_manager / "auth.db", config_dir=bare_manager)
    store = MeshAwareAuthStore(local, mesh=None, config_dir=bare_manager)
    try:
        yield store
    finally:
        store.close()


def service(root, auth, transport, **settings):
    subject = ClassificationService(config_dir=root, settings=settings)
    if auth is not None:
        subject.bind_advisory_route(auth, "fixture-session")
    subject._http = httpx.AsyncClient(
        transport=httpx.MockTransport(transport), follow_redirects=True
    )
    return subject


def answered(**answers):
    return httpx.Response(
        200,
        json={
            "answers": answers,
            "usage": {"total_input_tokens": 203, "total_output_tokens": 0, "cost": 123},
        },
    )


YES = {"type": "noul", "noul": 0.98, "confidence": 0.98}
PICK = {"type": "choice", "choice": "orchard", "probabilities": {"orchard": 0.9, "none": 0.1}}


@pytest.mark.parametrize(
    "location,host",
    [
        ("global", VERTEX),
        ("us", "aiplatform.us.rep.googleapis.com"),
        ("eu", "aiplatform.eu.rep.googleapis.com"),
    ],
)
async def test_vertex_native_hints_and_typed_answers(
    bare_manager, auth, monkeypatch, location, host
):
    auth.upsert_credential("google-vertex", {**CLOUD, "location": location})
    auth.upsert_credential("google", LOGIN)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "ambient")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fixture")
    rows = []

    def transport(req):
        assert req.method == "POST"
        assert (
            req.url
            == f"https://{host}/v1beta1/projects/fixture-project/locations/{location}/decisions"
        )
        assert req.headers["authorization"] == "Bearer synthetic-vertex"
        assert req.headers["x-goog-user-project"] == "fixture-project"
        assert "x-goog-api-key" not in req.headers
        body = json.loads(req.content)
        assert set(body) == {"input", "model", "questions"} and body["model"] == MODEL
        assert isinstance(body["input"], str)
        ((key, question),) = body["questions"].items()
        if key == "recommend_skill":
            assert "find apple" in body["input"] and set(question["criteria"]) == {
                "orchard",
                "none",
            }
            return answered(recommend_skill=PICK)
        if key == "action":
            assert body["input"] == "move meeting" and "criteria" not in question
            assert isinstance(CHECK.criteria, dict)
            assert all(
                text in question["instructions"]
                for text in [CHECK.instructions, *CHECK.criteria.values()]
            )
            return answered(action=YES)
        assert key == "urgency" and question["criteria"] == ["later", "now"]
        return answered(
            urgency={"type": "score", "score": 0.9, "probabilities": {"0": 0.1, "1": 0.9}}
        )

    subject = service(bare_manager, auth, transport)
    subject.bind_spend_sink(rows.append)
    try:
        assert await subject.provider_available() and not rows
        hint = await subject.recommend_resources(HINT, automatic=False)
        assert hint.vendor == "google-vertex" and hint.resources == tuple(HINT.candidates)
        assert (hint.input_tokens, hint.output_tokens, hint.cost_usd) == (203, 0, None)
        answer = await subject.decide(state="move meeting", question=CHECK)
        assert answer and answer.value == answer.confidence == 0.98
        assert await subject.decide(state="move meeting", question=CHECK) == answer
        score = Question("urgency", "score", "How urgent?", ("later", "now"))
        rated = await subject.decide(state="soon", question=score)
        assert rated and rated.value == 0.9 and rated.probabilities == {"0": 0.1, "1": 0.9}
        assert [(r.provider, r.model, r.funding, r.amount_micro) for r in rows] == [
            ("google-vertex", MODEL, "usage_based", None)
        ] * 3
    finally:
        await subject.aclose()


@pytest.mark.parametrize(
    "automatic,echo,receipt,expected",
    [
        (
            False,
            MODEL,
            {"model": MODEL, "basis": "billed", "amount_usd": 0.0001},
            (MODEL, "billed", 100),
        ),
        (
            True,
            "jev-1.13.0",
            {"model": "jev-1.13", "basis": "quote", "amount_usd": 0.000042},
            ("jev-1.13", "estimated", 42),
        ),
        (None, MODEL, None, (MODEL, "not_tracked", None)),
        (None, "jev-1.13.0", None, ("jev-1.13", "not_tracked", None)),
    ],
)
async def test_radient_suggestion_retries_preserve_route_and_actual_spend(
    manager, auth, automatic, echo, receipt, expected
):
    auth.upsert_credential("radient", LOGIN)
    auth.upsert_credential("google-vertex", CLOUD)
    seen, rows = [], []
    payload = {
        "model": echo,
        "answers": {"recommend_skill": PICK},
        "usage": {"input_tokens": 1000, "output_tokens": 0},
    }
    if receipt:
        payload["cost"] = {"v": 1, **receipt}

    def transport(req):
        seen.append(req)
        if len(seen) <= 2:
            return httpx.Response(401 if len(seen) == 1 else 403)
        return httpx.Response(200, json=payload)

    subject = service(manager, auth, transport)
    subject.bind_spend_sink(rows.append)
    try:
        hint = await subject.recommend_resources(HINT, automatic=automatic)
        assert hint.vendor == "radient" and hint.resources == tuple(HINT.candidates)
        assert (hint.input_tokens, hint.output_tokens) == (1000, 0)
        (row,) = rows
        assert (row.model, row.billing_basis, row.amount_micro) == expected
        assert (row.provider, row.units) == ("radient", 3)
        assert len(seen) == 3
        questions = build_questions(HINT.candidates).questions
        state = {"request": "find apple", "candidates": {"skills": ["orchard: does a thing"]}}
        for req in seen:
            assert req.url == "https://api.radienthq.com/v1/decisions"
            assert req.headers.get_list(ROUTE) == ["resource-suggestions-v1"]
            assert json.loads(req.content) == {
                "state": state,
                "questions": questions_payload(questions),
            }

        # Even the very same choice on the now-warm client is a typed call.
        answer = await subject.decide(state=json.dumps(state), question=questions[0])
        assert answer and answer.value == "orchard" and len(seen) == 4
        assert ROUTE not in seen[-1].headers
        assert json.loads(seen[-1].content)["model"] == "jev-1.16.0"
    finally:
        await subject.aclose()


@pytest.mark.parametrize(
    "settings,hint,model",
    [
        ({"vendor": "radient"}, HINT, "jev-1.16.0"),
        ({"model": "jev-1.13"}, HINT, "jev-1.13"),
        ({"model": "custom"}, HINT, "custom"),
        ({"maxStateChars": 32}, HINT, "jev-1.16.0"),  # ladder dropped the roster
        (
            {},
            RecommendationRequest("find apple", None, [candidate(" ", description="")]),
            "jev-1.16.0",
        ),
        ({"auto": False}, HINT, None),
    ],
)
async def test_radient_pins_and_ineligible_states_do_not_opt_in(manager, settings, hint, model):
    seen = []

    def transport(req):
        seen.append(req)
        return answered(recommend_skill={"type": "choice", "choice": "none"})

    subject = service(manager, None, transport, classification=settings)
    try:
        result = await subject.recommend_resources(hint)
        if model is None:
            assert result.skipped == "disabled" and not seen
        else:
            assert result.vendor == "radient"
            (req,) = seen
            assert ROUTE not in req.headers
            assert json.loads(req.content)["model"] == model
    finally:
        await subject.aclose()


async def test_only_radient_gets_the_route_when_a_suggestion_falls_through(manager, auth):
    auth.upsert_credential("google-vertex", CLOUD)
    auth.upsert_credential("google", LOGIN)
    seen = []

    def transport(req):
        seen.append((req.url.host, req.headers.get(ROUTE), json.loads(req.content)))
        if req.url.host == RADIENT:
            return httpx.Response(307, headers={"location": "https://elsewhere.invalid/"})
        if req.url.host == "openrouter.ai":
            return answered(recommend_skill=PICK)
        return httpx.Response(503)

    subject = service(manager, auth, transport)
    try:
        roster = [
            candidate("orchard", kind=k) for k in ("skill", "guide", "mcp", "tool", "project")
        ]
        request = RecommendationRequest("find apple", "fruit", roster)
        hint = await subject.recommend_resources(request, automatic=False)
        assert hint.vendor == "openrouter"
        assert seen[0][2]["state"]["context"] == "fruit"
        assert set(seen[0][2]["questions"]) == {f"recommend_{item.kind}" for item in roster}
        assert [(host, header, body.get("model")) for host, header, body in seen] == [
            (RADIENT, "resource-suggestions-v1", None),
            (VERTEX, None, MODEL),
            (STUDIO, None, MODEL),
            (TYPESAFE, None, "jev-1.16.0"),
            ("openrouter.ai", None, "typesafe/jev-1.16"),
        ]
        assert seen[-1][2] == {**seen[0][2], "model": "typesafe/jev-1.16"}
    finally:
        await subject.aclose()


async def test_radient_success_skips_google_then_refusal_uses_studio_and_falls_through(
    bare_manager, auth, monkeypatch
):
    for key in ["RADIENT_API_KEY", "TYPESAFE_API_KEY", "OPENROUTER_API_KEY"]:
        monkeypatch.setenv(key, "fixture")
    auth.upsert_credential("google-vertex", CLOUD)
    auth.upsert_credential("google", LOGIN)
    events, rows = [], []
    original = auth.get_oauth_access

    async def observe(provider, session_id, **kwargs):
        assert kwargs == {"read_only": True, "model_id": MODEL, "local_oauth_only": True}
        assert session_id == "fixture-session"
        events.append(provider)
        return await original(provider, session_id, **kwargs)

    monkeypatch.setattr(auth, "get_oauth_access", observe)

    def transport(req):
        events.append(req.url.host)
        if events == [RADIENT]:
            return answered(action=YES)
        if req.url.host == STUDIO:
            assert req.url == "https://generativelanguage.googleapis.com/v1beta/decisions"
            assert req.headers["x-goog-api-key"] == "synthetic-studio"
            assert "authorization" not in req.headers and "x-goog-user-project" not in req.headers
            if events.count(STUDIO) == 1:
                return answered(action=YES)
            return httpx.Response(307, headers={"location": "https://elsewhere.invalid/"})
        if req.url.host == VERTEX:
            return httpx.Response(400, json={"error": {"message": "invalid question"}})
        if req.url.host == "openrouter.ai":
            return answered(action=YES)
        return httpx.Response(503)

    subject = service(bare_manager, auth, transport)
    subject.bind_spend_sink(rows.append)
    try:
        assert await subject.decide(state="first", question=CHECK)
        assert events == [RADIENT]
        assert await subject.decide(state="second", question=CHECK)
        assert events == [RADIENT, RADIENT, "google-vertex", VERTEX, STUDIO]
        assert [(r.provider, r.status) for r in rows] == [
            ("radient", "ok"),
            ("radient", "failed"),
            ("google-vertex", "failed"),
            ("google", "ok"),
        ]
        assert rows[-1].funding == "api_key" and rows[-1].amount_micro is None
        assert await subject.decide(state="third", question=CHECK)
        assert events[-6:] == [RADIENT, "google-vertex", VERTEX, STUDIO, TYPESAFE, "openrouter.ai"]
    finally:
        await subject.aclose()


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"other": YES},
        {"action": YES, "other": YES},
        {"action": []},
        '{"action":{"type":"noul","noul":0.1},"action":{"type":"noul","noul":0.9}}',
        {"action": {"type": "choice", "noul": 0.1}},
        {"action": {"type": "noul", "choice": "bad", "noul": 0.1}},
        *(
            {"action": {**YES, "noul": n}}
            for n in [True, -1, 1.01, "0", None, float("nan"), float("inf")]
        ),
        {"action": {**YES, "confidence": False}},
        {"action": {**YES, "probabilities": []}},
    ],
)
async def test_malformed_answers_fail_over_without_poisoning_question(
    bare_manager, auth, monkeypatch, bad
):
    auth.upsert_credential("google", LOGIN)
    monkeypatch.setenv("TYPESAFE_API_KEY", "fixture")
    hosts = []

    def transport(req):
        hosts.append(req.url.host)
        if req.url.host == STUDIO and hosts.count(STUDIO) == 1:
            body = bad if isinstance(bad, str) else json.dumps(bad)
            return httpx.Response(200, content='{"answers":' + body + "}")
        return answered(action=YES)

    subject = service(bare_manager, auth, transport)
    try:
        # Exercise malformed responses, not deadline expiry: a slow preflight on
        # a busy worker must not consume Studio's share before its first POST.
        loop = asyncio.get_running_loop()
        now = loop.time()
        with monkeypatch.context() as patch:
            patch.setattr(loop, "time", lambda: now)
            for state in ("one", "two"):
                answer = await subject.decide(state=state, question=CHECK)
                assert answer and answer.value == 0.98
        assert hosts == [STUDIO, TYPESAFE, STUDIO]
    finally:
        await subject.aclose()


@pytest.mark.parametrize(
    "kind,bad",
    [
        ("choice", {"choice": "invented"}),
        ("choice", {"choice": "yes", "probabilities": {"yes": 1, "invented": 0}}),
        ("choice", {"choice": "yes", "probabilities": {"yes": 2, "no": 0}}),
        ("score", {"score": 2}),
        ("score", {"score": True}),
        ("score", {"score": 0.2, "legend": {"0": "unrelated"}}),
    ],
)
async def test_bad_options_and_rubric_fall_through(bare_manager, auth, monkeypatch, kind, bad):
    auth.upsert_credential("google-vertex", CLOUD)
    monkeypatch.setenv("TYPESAFE_API_KEY", "fixture")
    hosts = []

    def transport(req):
        hosts.append(req.url.host)
        if len(hosts) == 1:
            return answered(q={"type": kind, **bad})
        return answered(q={"choice": "yes", "score": 1})

    criteria = ("later", "now") if kind == "score" else {"yes": "accept", "no": "reject"}
    question = Question("q", kind, "Approve?", criteria)
    subject = service(bare_manager, auth, transport)
    try:
        assert await subject.decide(state="test", question=question)
        assert hosts == [VERTEX, TYPESAFE]
    finally:
        await subject.aclose()


async def test_unbound_login_changes_reclaim_warm_route_and_logout(bare_manager, auth):
    hosts = []

    def transport(req):
        hosts.append(req.url.host)
        return answered(recommend_skill=PICK)

    subject = service(bare_manager, None, transport)
    try:
        assert not await subject.provider_available()
        login = auth.upsert_credential("google", LOGIN)
        assert await subject.provider_available()
        assert (await subject.recommend_resources(HINT)).vendor == "google"
        cloud = auth.upsert_credential("google-vertex", CLOUD)
        other = RecommendationRequest("other apple", None, HINT.candidates)
        assert (await subject.recommend_resources(other, automatic=False)).vendor == "google-vertex"
        auth.disable_credential(login.id, "logout")
        auth.disable_credential(cloud.id, "logout")
        assert await subject.decide(state="after logout", question=CHECK) is None
        assert hosts == [STUDIO, VERTEX]
    finally:
        await subject.aclose()


@pytest.mark.parametrize(
    "setting", [{"auto": False}, {"vendor": "typesafe"}, {"model": "explicit"}]
)
async def test_explicit_routes_and_off_never_probe_google(bare_manager, auth, setting, monkeypatch):
    auth.upsert_credential("google-vertex", CLOUD)
    auth.upsert_credential("google", LOGIN)
    calls = []
    monkeypatch.setattr(auth, "get_oauth_access", lambda *a, **kw: calls.append(a))
    subject = service(bare_manager, auth, lambda r: calls.append(r), **setting)
    try:
        assert not await subject.provider_available()
        assert not await subject.decide(state="test", question=CHECK)
        assert (await subject.recommend_resources(HINT, automatic=True)).skipped in {
            "disabled",
            "no-vendor",
        }
        assert not calls
    finally:
        await subject.aclose()


@pytest.mark.parametrize(
    "mode", ["ambient", "migrated", "mesh", "owner", "override", "expired", "region", "project"]
)
async def test_ineligible_credentials_never_authorize_native_posts(
    bare_manager, auth, monkeypatch, mode
):
    monkeypatch.setenv("GOOGLE_AI_STUDIO_API_KEY", "synthetic-ambient")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "synthetic-ambient")
    store_row(bare_manager, "GOOGLE_AI_STUDIO_API_KEY", "synthetic-provider-key")
    providers = []
    original = auth.get_oauth_access

    async def observe(provider, *args, **kwargs):
        providers.append(provider)
        return await original(provider, *args, **kwargs)

    monkeypatch.setattr(auth, "get_oauth_access", observe)
    if mode == "migrated":
        auth.upsert_credential("google", {**LOGIN, "source": "migration"})
    if mode in {"mesh", "owner", "override"}:
        for provider, login in [("google", LOGIN), ("google-vertex", CLOUD)]:
            extra = {"mesh_origin": {"owner": "other"}} if mode == "mesh" else {}
            auth.upsert_credential(provider, {**login, **extra})
            if mode == "override":
                auth.set_config_api_key(provider, "synthetic-gateway")
        if mode == "owner":
            auth.set_binding_reader(lambda _: SimpleNamespace(policy="owner", owner_device="other"))
    if mode == "expired":
        auth.upsert_credential("google-vertex", {**CLOUD, "expires": 1})
    if mode == "region":
        auth.upsert_credential("google-vertex", {**CLOUD, "location": "us-central1"})
    if mode == "project":
        auth.upsert_credential("google-vertex", {**CLOUD, "project_id": ""})
    calls = []
    monkeypatch.setattr(auth, "_borrow", lambda *a, **kw: calls.append(a))
    subject = service(bare_manager, auth, lambda r: calls.append(r))
    try:
        assert not await subject.provider_available()
        assert not await subject.decide(state="test", question=CHECK)
        assert set(providers) <= {"google-vertex"}
        assert not calls
    finally:
        await subject.aclose()


@pytest.mark.parametrize(
    "lane,hosts",
    [
        ("hint", [VERTEX, STUDIO]),
        ("typed", [VERTEX, STUDIO, TYPESAFE]),
        ("detached", [STUDIO, "openrouter.ai"]),
        ("hint", [RADIENT, VERTEX, TYPESAFE]),
    ],
)
async def test_slow_google_leaves_time_for_later_logins(
    bare_manager, auth, monkeypatch, lane, hosts
):
    if RADIENT in hosts:
        monkeypatch.setenv("RADIENT_API_KEY", "fixture")
    if VERTEX in hosts:
        auth.upsert_credential("google-vertex", CLOUD)
    if STUDIO in hosts:
        auth.upsert_credential("google", LOGIN)
    if TYPESAFE in hosts:
        monkeypatch.setenv("TYPESAFE_API_KEY", "fixture")
    if "openrouter.ai" in hosts:
        monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    posts, rows = [], []

    async def transport(req):
        posts.append(req.url.host)
        if req.url.host == RADIENT:
            return httpx.Response(503)
        if req.url.host != hosts[-1]:
            # No HTTP timeout in MockTransport: only a real inner cancellation
            # can move on, and the next request must not race this one.
            await asyncio.Event().wait()
        if lane == "typed":
            return answered(action=YES)
        return answered(recommend_skill=PICK)

    subject = service(bare_manager, auth, transport, timeoutMs=500)
    subject.bind_spend_sink(rows.append)
    try:
        if lane == "typed":
            assert await subject.decide(state="move meeting", question=CHECK)
        else:
            result = await subject.recommend_resources(HINT, automatic=lane == "detached")
            assert result.resources == tuple(HINT.candidates), result.skipped
        assert posts == hosts
        assert [r.status for r in rows] == [
            "failed" if host == RADIENT else "cancelled" for host in hosts[:-1]
        ] + ["ok"]
        assert all(r.amount_micro is None for r in rows if r.status == "cancelled")
        assert subject._consecutive_failures == 0
    finally:
        await subject.aclose()


@pytest.mark.parametrize("provider,grant", [("google-vertex", CLOUD), ("google", LOGIN)])
async def test_sole_google_login_keeps_the_entire_deadline(bare_manager, auth, provider, grant):
    auth.upsert_credential(provider, grant)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 1.5
    budgets = []

    def transport(req):
        # The timeout was computed *before* dispatch: it must still cover all
        # remaining time, regardless of how long credential resolution took.
        budgets.append((req.extensions["timeout"]["read"], deadline - loop.time()))
        return answered(recommend_skill=PICK)

    subject = service(bare_manager, auth, transport)
    try:
        hint = await subject.recommend_resources(HINT, automatic=False, deadline=deadline)
        assert hint.vendor == provider
        ((budget, remaining),) = budgets
        assert budget >= remaining > 0
    finally:
        await subject.aclose()


@pytest.mark.parametrize("loss", ["expiry", "owner"])
async def test_warm_google_loss_without_a_post_is_not_a_failure(
    bare_manager, auth, monkeypatch, loss
):
    now = AuthStore._now_ms()
    expires = now + OAUTH_REFRESH_SKEW_MS + 300_000
    auth.upsert_credential("google-vertex", {**CLOUD, "expires": expires})
    posts, rows = [], []

    def transport(req):
        posts.append(req.url.host)
        return answered(action=YES)

    subject = service(bare_manager, auth, transport)
    subject.bind_spend_sink(rows.append)
    try:
        assert await subject.decide(state="warm", question=CHECK)
        if loss == "expiry":
            monkeypatch.setattr(AuthStore, "_now_ms", staticmethod(lambda: expires))
        else:
            auth.set_binding_reader(lambda _: SimpleNamespace(policy="owner", owner_device="other"))
        available = await subject.provider_available()
        result = await subject.recommend_resources(HINT, automatic=False)
        assert (available, result.skipped, subject._consecutive_failures) == (False, "no-vendor", 0)
        assert posts == [VERTEX] and len(rows) == 1
        if loss == "owner":
            auth.set_binding_reader(lambda _: None)
            assert await subject.provider_available()
            assert await subject.decide(state="restored", question=CHECK)
            assert posts == [VERTEX, VERTEX]
    finally:
        await subject.aclose()


@pytest.mark.parametrize("legacy", [False, True])
async def test_owner_lost_after_selection_counts_only_real_errors(
    bare_manager, auth, monkeypatch, legacy
):
    auth.upsert_credential("google-vertex", CLOUD)
    if legacy:
        auth.upsert_credential("typesafe", {**LOGIN, "key": "synthetic-legacy"})
    posts, rows = [], []
    original = auth.get_oauth_access

    async def lose_ownership(*args, **kwargs):
        grant = await original(*args, **kwargs)
        auth.set_binding_reader(lambda _: SimpleNamespace(policy="owner", owner_device="other"))
        return grant

    def refuse(req):
        posts.append(req.url.host)
        return httpx.Response(401)

    monkeypatch.setattr(auth, "get_oauth_access", lose_ownership)
    subject = service(bare_manager, auth, refuse)
    subject.bind_spend_sink(rows.append)
    try:
        hint = await subject.recommend_resources(HINT, automatic=False)
        assert hint.skipped == ("error" if legacy else "no-vendor")
        assert subject._consecutive_failures == int(legacy)
        assert posts == ([TYPESAFE, TYPESAFE] if legacy else [])
        assert [(r.provider, r.status) for r in rows] == (
            [("typesafe", "failed")] if legacy else []
        )
    finally:
        await subject.aclose()


async def test_warm_typed_login_race_and_cancellation(bare_manager, auth, monkeypatch):
    # Exercise caller cancellation inside the shorter Google deadline. It
    # must not be mistaken for an invitation to POST to the working fallback.
    monkeypatch.setenv("TYPESAFE_API_KEY", "synthetic")
    auth.upsert_credential("google-vertex", CLOUD)
    hosts, rows = [], []
    started = asyncio.Event()

    async def transport(req):
        hosts.append(req.url.host)
        if len(hosts) == 2:
            started.set()
            await asyncio.Event().wait()
        return answered(action=YES)

    subject = service(bare_manager, auth, transport)
    subject.bind_spend_sink(rows.append)
    try:
        assert await subject.decide(state="first", question=CHECK)
        async with asyncio.timeout(3):
            pending = asyncio.create_task(subject.decide(state="second", question=CHECK))
            await started.wait()
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        original = auth.get_oauth_access

        async def login(*args, **kwargs):
            grant = await original(*args, **kwargs)
            monkeypatch.setenv("RADIENT_API_KEY", "new-login")
            return grant

        monkeypatch.setattr(auth, "get_oauth_access", login)
        assert await subject.decide(state="third", question=CHECK)
        assert hosts == [VERTEX, VERTEX, RADIENT]
        assert [(r.provider, r.status) for r in rows] == [
            ("google-vertex", "ok"),
            ("google-vertex", "cancelled"),
            ("radient", "ok"),
        ]
    finally:
        await subject.aclose()
