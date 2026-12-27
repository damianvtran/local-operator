"""Screening walks the operator's configured fallback chain (live incident fix).

THE INCIDENT: a screening request is ``isolated=True`` and failover disables
its own retry/fallback for isolated requests, so screening made ONE attempt on
the configured default. 47 ProviderErrors on that default reached the
screening breaker and parked inbound messages while the configured
``retry.fallbackChains.default`` was never tried.

THE RIG: the SHIPPED composition (``run_screening_cycle``) with the REAL
production factory (``make_screening_runner``): its wire guard, the charging
transport proxy, the selected-route check at ``_transport_for_url``, the
per-hop (provider, model) tuple check, the pipeline's step-13 identity check,
the durable receipt, breaker and hold rows. Only two things are faked: the
vendor wire client that ``create_stream_fn`` would build (it POSTs through the
dedicated guarded client exactly as a real client does) and the physical
transport underneath (``httpx.MockTransport``). No network.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.harness.types import (
    StreamEndEvent,
    StreamModelEvent,
    StreamTextDelta,
)
from local_operator.model.configure import build_model_spec
from local_operator.providers.failover import ProviderError
from local_operator.team_bridge import scheduler as _scheduler
from local_operator.team_bridge.model_boundary import (
    DefaultSelection,
    ScreenChainRunner,
    ScreenModelRunner,
    _ScreeningStreamRefused,
    resolve_screening_chain,
    screening_failure_class,
)
from local_operator.team_bridge.store import (
    Store,
    _owner_key,
    policy_serving_models,
    receipt_authority,
    state_db_path,
)
from tests.unit.team_bridge.test_screening import _consent_status, _item, _setup

#: The monkeypatch of the running test, so ``_config`` can install the chain.
_MONKEYPATCH: list[pytest.MonkeyPatch] = []


@pytest.fixture(autouse=True)
def _chain_rig(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Let each test name its hops; every provider counts as credentialed.

    The screening chain is the PREFERRED table walked in order, then the
    receiver's own cascade (``model_boundary.resolve_screening_chain``). This
    rig expresses "hop 0 then hop 1" by installing the fixture models AS the
    preferred table, with the same pairs as the configured default, so the
    cascade stage adds nothing. Which models are preferred, and the cascade
    itself, are pinned in ``test_screening_model_allowlist.py``; this file pins
    the WALK (what advances, what holds, identity, breaker, receipts).
    """

    from local_operator.team_bridge import model_boundary

    monkeypatch.setattr(
        model_boundary,
        "_credentialed_providers",
        lambda _config_dir: {"openai", "deepseek", "openrouter"},
    )
    _MONKEYPATCH.append(monkeypatch)
    yield
    _MONKEYPATCH.pop()


DELIVER = "VERDICT: deliver\nREASON: ordinary."
HOLD = "VERDICT: hold\nREASON: needs a human."
VENDOR_CANARY = "VENDOR-PROSE-CANARY upstream exploded"
#: How the fake vendor recognises the screening ROUTE canary's prompt (S-9).
_CANARY_MARK = "Team Bridge route check"


def _config(tmp_path: Path, *, chain: list[str] | None) -> None:
    """Default ``openai/gpt-5.4``; ``chain`` lists the hops after it, in order."""

    from local_operator.team_bridge import model_boundary

    (tmp_path / "config.yml").write_text("values:\n  hosting: openai\n  model_name: gpt-5.4\n")
    table = [("openai", "gpt-5.4")]
    for entry in chain or ():
        provider, _, model = entry.partition("/")
        table.append((provider, model))
    _MONKEYPATCH[-1].setattr(model_boundary, "SCREENING_EVALUATED_MODELS", tuple(table))


class _Wire:
    """The vendor side: scripted per model id, observed per physical send."""

    def __init__(self, script: dict[str, Any]) -> None:
        # model_id -> ("fail", status) | ("reply", text) | ("reply_as", provider, text)
        #           | ("end", stop_reason): a completed stream with that terminal
        self.script = script
        self.sends: list[dict[str, Any]] = []
        # Model ids the hop runner asked the GUARDED client for, and model ids
        # the fake failover layer refused without ever reaching it. Both lists
        # exist so a test can prove WHICH failure shape it exercised: the
        # production refusal is raised above the guard, so a test that reaches
        # the guard is not testing production's layering (B1, PR #3212).
        self.guard_entries: list[str] = []
        self.failover_entries: list[str] = []
        # The content-free route canary (PR #4212 S-9) rides the same chain; its
        # sends are kept apart so a test reads the MESSAGE's walk, and it may be
        # scripted on its own (``None``: the same script as the message).
        self.canary_sends: list[dict[str, Any]] = []
        self.canary_script: dict[str, Any] | None = None
        # Canary entries at the failover/guard seams too, kept apart from the
        # message's lists just like ``canary_sends`` so S-9 canary probes never
        # masquerade as extra message hops.
        self.canary_failover_entries: list[str] = []
        self.canary_guard_entries: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        import json

        payload = json.loads(request.content or b"{}")
        if payload.pop("canary", False):
            self.canary_sends.append(payload)
            action = (self.canary_script or self.script)[payload["model"]]
        else:
            self.sends.append(payload)
            action = self.script[payload["model"]]
        if action[0] == "fail":
            return httpx.Response(action[1], json={"error": VENDOR_CANARY})
        if action[0] == "reply_as":
            return httpx.Response(200, json={"text": action[2], "provider": action[1]})
        if action[0] == "end":
            return httpx.Response(200, json={"text": "", "stop_reason": action[1]})
        return httpx.Response(200, json={"text": action[1]})


def _install_wire(
    monkeypatch: pytest.MonkeyPatch,
    wire: _Wire,
    *,
    prewire: dict[str, BaseException] | None = None,
    postwire: dict[str, BaseException] | None = None,
    failover: dict[str, BaseException] | None = None,
) -> None:
    """Fake ONLY the vendor client, the physical transport and, optionally, the
    failover dispatch loop.

    ``failover`` raises for a model id from a STAND-IN FOR THE FAILOVER LAYER —
    the hop runner's stream fn answers before the guarded client is entered,
    which is where production refuses: the dispatch loop calls
    ``_no_credential_error`` and breaks, so the guard never runs and its send
    count has no verdict to offer (B1, PR #3212). ``prewire`` raises inside the
    guarded client instead (the guard's own shape), ``postwire`` AFTER the POST
    returned (a status-less failure classified from provider text). The three
    provenances stay distinguishable through ``wire.failover_entries`` and
    ``wire.guard_entries``.
    """

    from local_operator.model import configure as _configure

    real_transport = httpx.AsyncHTTPTransport

    def mock_transport(*_args: Any, **_kwargs: Any) -> Any:
        return httpx.MockTransport(wire.handler)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", mock_transport)

    def fake_create_stream_fn(
        auth_store: Any,
        settings: Any = None,
        *,
        session_id: Any = None,
        wrap_client: Any = None,
        http_client: Any = None,
        **_: Any,
    ) -> Any:
        assert session_id == "team-bridge-screen"
        assert wrap_client is not None and http_client is not None

        class VendorClient:
            _http = http_client

            def stream(self, request: Any, api_key: Any, oauth_access: Any = None) -> Any:
                mid = request.model.model_id
                refusal = (prewire or {}).get(mid)
                if refusal is not None:
                    # PRODUCTION SHAPE: the auth store refuses while the
                    # request is being built, so NO byte ever reaches the
                    # transport (the guard's send count stays 0).
                    raise refusal

                async def gen() -> Any:
                    # Through the dedicated GUARDED client: route check at
                    # selection, then the charging proxy, then the mock wire.
                    response = await http_client.post(
                        f"https://{request.model.provider}.invalid/v1/chat",
                        json={
                            "provider": request.model.provider,
                            "model": request.model.model_id,
                            "temperature": request.temperature,
                            "isolated": request.isolated,
                            "canary": _CANARY_MARK in repr(request),
                        },
                    )
                    if response.status_code >= 400:
                        # The vendor's own words only when a test scripts them
                        # (``{"error": {"message": ...}}``); otherwise the canary.
                        error = response.json().get("error")
                        text = error.get("message") if isinstance(error, dict) else None
                        raise ProviderError(response.status_code, text or VENDOR_CANARY)
                    after = (postwire or {}).get(mid)
                    if after is not None:
                        # AFTER the send: in-band provider text, status-less.
                        raise after
                    body = response.json()
                    served = request.model.model_copy(
                        update={"provider": body.get("provider", request.model.provider)}
                    )
                    yield StreamModelEvent(model=served)
                    if body["text"]:
                        yield StreamTextDelta(delta=body["text"])
                    yield StreamEndEvent(stop_reason=body.get("stop_reason", "stop"))

                return gen()

        guard = wrap_client(VendorClient())

        class StreamFn:
            def __call__(self, request: Any, signal: Any) -> Any:
                mid = request.model.model_id
                is_canary = _CANARY_MARK in repr(request)
                refusal = (failover or {}).get(mid)
                if refusal is not None:
                    # PRODUCTION SHAPE (B1): the failover dispatch loop refuses
                    # the hop from its credential cascade and breaks BEFORE the
                    # guarded client is called. Raising here — not inside the
                    # guard — is what makes this a failover-layer test.
                    entries = wire.canary_failover_entries if is_canary else wire.failover_entries
                    entries.append(mid)
                    raise refusal
                (wire.canary_guard_entries if is_canary else wire.guard_entries).append(mid)
                return guard.stream(request, "k")

            async def close(self) -> None:
                return None

        return StreamFn()

    monkeypatch.setattr(_configure, "create_stream_fn", fake_create_stream_fn)
    assert real_transport is not None


def _cycle(tmp_path: Path, owner: Any, message_id: str = "bmsg_1", body: str | None = None) -> Any:
    raw = _consent_status(owner, {"version": "bridge_consent_v1", "text": "v1 consent"})
    verified = _scheduler.VerifiedStatus(_scheduler._VERIFIED_TOKEN, raw)

    async def fetch() -> Any:
        return verified

    async def drive() -> Any:
        return await _scheduler.run_screening_cycle(
            config_dir=tmp_path,
            owner=owner,
            items=[_item(message_id=message_id) if body is None else _item(body, message_id)],
            auth_store=None,
            status_fetcher=fetch,
        )

    return asyncio.run(drive())


def _rows(tmp_path: Path, sql: str, *args: Any) -> list[tuple[Any, ...]]:
    with closing(sqlite3.connect(state_db_path(tmp_path))) as db, db:
        return db.execute(sql, args).fetchall()


# -- (a) hop 0 fails, hop 1 serves: one verdict, end-to-end identity accepted --


def test_hop0_provider_error_falls_over_to_hop1_and_delivers(tmp_path, monkeypatch) -> None:
    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"gpt-5.4": ("fail", 503), "deepseek-flash": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire)

    result = _cycle(tmp_path, owner)

    assert result is not None and result.disposition == "deliver"
    assert result.receipt.model == "deepseek-flash"
    # Both hops were physically sent THROUGH their own guard (charged rows),
    # each isolated, each at temperature 0.
    assert [(s["provider"], s["model"]) for s in wire.sends] == [
        ("openai", "gpt-5.4"),
        ("deepseek", "deepseek-flash"),
    ]
    assert all(s["isolated"] is True and s["temperature"] == 0.0 for s in wire.sends)
    assert len(_rows(tmp_path, "SELECT 1 FROM screening_attempts WHERE kind = 'http'")) == 2
    # The DURABLE receipt carries hop 1's identity: the per-hop guard, the
    # step-13 check and the finish's approved-map check all accepted it.
    assert _rows(
        tmp_path,
        "SELECT model, verdict FROM screening_receipts WHERE owner_key = ? AND message_id = ?",
        _owner_key(owner),
        "bmsg_1",
    ) == [("deepseek-flash", "allow")]
    assert store.screening_breaker_state(owner) is None
    assert store.screening_hold(owner, "bmsg_1") is None
    # The published policy row stays hop 0's: no epoch/revision churn.
    assert (store.current_screening_policy(owner) or {})["default_model"] == "gpt-5.4"


# -- (b) every hop fails: ONE breaker failure, one hold, chain_exhausted -------


def test_every_hop_failing_is_one_breaker_failure_and_one_classed_hold(
    tmp_path, monkeypatch
) -> None:
    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash", "openrouter/qa-model"])
    wire = _Wire(
        {
            "gpt-5.4": ("fail", 503),
            "deepseek-flash": ("fail", 429),
            "qa-model": ("fail", 504),
        }
    )
    _install_wire(monkeypatch, wire)

    result = _cycle(tmp_path, owner)

    assert result.disposition == "hold" and result.hold_code == "screening_model_unavailable"
    assert [s["model"] for s in wire.sends] == ["gpt-5.4", "deepseek-flash", "qa-model"]
    breaker = store.screening_breaker_state(owner)
    assert breaker is not None and int(breaker["failures"]) == 1
    holds = _rows(
        tmp_path,
        "SELECT hold_code, failure_class FROM screening_holds WHERE owner_key = ?",
        _owner_key(owner),
    )
    # Every hop failed on a route error: nothing could screen, so this is the
    # owner-notice hold, still classed by the chain walk.
    assert holds == [("screening_model_unavailable", "chain_exhausted")]
    assert _rows(tmp_path, "SELECT 1 FROM screening_receipts") == []
    # No vendor prose was persisted anywhere.
    assert VENDOR_CANARY.encode() not in state_db_path(tmp_path).read_bytes()


# -- (c) a model HOLD verdict is a verdict: hop 1 is never called --------------


def test_model_hold_verdict_stops_the_walk(tmp_path, monkeypatch) -> None:
    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"gpt-5.4": ("reply", HOLD), "deepseek-flash": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire)

    result = _cycle(tmp_path, owner)

    assert result.disposition == "hold" and result.hold_code == "model_hold"
    assert [s["model"] for s in wire.sends] == ["gpt-5.4"]
    assert store.screening_breaker_state(owner) is None
    assert _rows(tmp_path, "SELECT failure_class FROM screening_holds") == [(None,)]


def test_chain_runner_never_builds_hop1_after_a_verdict_or_stream_refusal() -> None:
    hops = [
        DefaultSelection("openai", "gpt-5.4", build_model_spec("openai", "gpt-5.4")),
        DefaultSelection(
            "deepseek", "deepseek-flash", build_model_spec("deepseek", "deepseek-flash")
        ),
    ]
    built: list[str] = []

    class Hop:
        def __init__(self, outcome: Any) -> None:
            self.outcome = outcome

        async def acall(self, prompt: str, *, default_model: str, **_: Any) -> Any:
            if isinstance(self.outcome, BaseException):
                raise self.outcome
            return self.outcome

    def factory(outcomes: dict[str, Any]) -> Any:
        def build(hop: DefaultSelection) -> Any:
            built.append(hop.model_id)
            return Hop(outcomes[hop.model_id])

        return build

    runner = ScreenChainRunner(
        hops, factory({"gpt-5.4": (HOLD, "gpt-5.4"), "deepseek-flash": (DELIVER, "deepseek-flash")})
    )
    assert asyncio.run(runner.acall("p", default_model="gpt-5.4")) == (HOLD, "gpt-5.4")
    assert built == ["gpt-5.4"]

    # A hop's own reply refused (length cut, tool use) is that model's answer
    # to these bytes: it propagates, and a second screener never overrules it.
    built.clear()
    runner = ScreenChainRunner(
        hops,
        factory(
            {
                "gpt-5.4": _ScreeningStreamRefused("length"),
                "deepseek-flash": (DELIVER, "deepseek-flash"),
            }
        ),
    )
    with pytest.raises(_ScreeningStreamRefused):
        asyncio.run(runner.acall("p", default_model="gpt-5.4"))
    assert built == ["gpt-5.4"]


# -- (d) tuple exactness: a foreign provider serving an approved id is refused --


def test_foreign_provider_serving_an_approved_model_id_is_refused(tmp_path, monkeypatch) -> None:
    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    # hop 0 fails; hop 1's wire claims to be served by ANOTHER provider under
    # the approved id "deepseek-flash". The id alone must not admit.
    wire = _Wire({"gpt-5.4": ("fail", 503), "deepseek-flash": ("reply_as", "openrouter", DELIVER)})
    _install_wire(monkeypatch, wire)

    result = _cycle(tmp_path, owner)

    assert result.disposition == "hold" and result.hold_code == "screening_model_unavailable"
    assert _rows(tmp_path, "SELECT 1 FROM screening_receipts") == []
    assert _rows(tmp_path, "SELECT failure_class FROM screening_holds") == [("chain_exhausted",)]

    # The same refusal at the hop runner itself, without a chain around it.
    selection = DefaultSelection(
        "deepseek", "deepseek-flash", build_model_spec("deepseek", "deepseek-flash")
    )
    foreign = build_model_spec("deepseek", "deepseek-flash").model_copy(
        update={"provider": "openrouter"}
    )

    class Fn:
        def __call__(self, request: Any, signal: Any) -> Any:
            async def gen() -> Any:
                yield StreamModelEvent(model=foreign)
                yield StreamTextDelta(delta=DELIVER)
                yield StreamEndEvent(stop_reason="stop")

            return gen()

    assert ScreenModelRunner(Fn(), selection)("p", default_model="deepseek-flash") == ("", None)


def test_each_hop_approves_only_its_own_tuple(tmp_path) -> None:
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    hops = resolve_screening_chain(tmp_path)
    assert [(h.provider, h.model_id) for h in hops] == [
        ("openai", "gpt-5.4"),
        ("deepseek", "deepseek-flash"),
    ]
    assert hops[1].approved_tuples == frozenset({("deepseek", "deepseek-flash")})
    assert hops[0].approved_tuples == frozenset({("openai", "gpt-5.4")})


# -- (e) a one-entry table is a single attempt -----------------------------------


def test_a_single_evaluated_model_is_a_single_attempt(tmp_path, monkeypatch) -> None:
    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=None)
    assert [h.model_id for h in resolve_screening_chain(tmp_path)] == ["gpt-5.4"]
    wire = _Wire({"gpt-5.4": ("fail", 503), "deepseek-flash": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire)

    result = _cycle(tmp_path, owner)

    assert result.disposition == "hold" and result.hold_code == "screening_model_unavailable"
    assert [s["model"] for s in wire.sends] == ["gpt-5.4"]
    breaker = store.screening_breaker_state(owner)
    assert breaker is not None and int(breaker["failures"]) == 1
    # One hop whose ROUTE failed is still the whole chain failing (R2-2, PR #4212):
    # the breaker must record route evidence, or its holds would never age.
    assert _rows(tmp_path, "SELECT failure_class FROM screening_holds") == [("chain_exhausted",)]


def test_failure_class_is_derived_from_type_never_prose() -> None:
    assert screening_failure_class(ProviderError(401, "x", auth_error=True)) == "auth_unusable"
    assert screening_failure_class(ProviderError(429, "x", kind="quota")) == "quota"
    assert screening_failure_class(ProviderError(None, "x", kind="timeout")) == "timeout"
    assert screening_failure_class(ProviderError(502, "x")) == "provider_5xx"
    assert screening_failure_class(_ScreeningStreamRefused("length")) == "stream_refused"
    assert screening_failure_class(asyncio.TimeoutError()) == "timeout"
    assert screening_failure_class(RuntimeError("quota exceeded 503")) == "other"
    tagged = ProviderError(502, "x")
    setattr(tagged, "tb_chain_exhausted", True)
    assert screening_failure_class(tagged) == "chain_exhausted"


# -- (f) migration: a store whose screening_holds predates failure_class -------

_PRE_CHANGE_HOLDS_DDL = """
CREATE TABLE screening_holds (
    owner_key TEXT NOT NULL,
    message_id TEXT NOT NULL,
    hold_code TEXT NOT NULL,
    retry_at REAL,
    created_at REAL NOT NULL,
    PRIMARY KEY (owner_key, message_id)
)
"""


def test_old_holds_table_gains_failure_class_and_keeps_its_rows(tmp_path) -> None:
    store, owner = _setup(tmp_path)
    key = _owner_key(owner)
    # Rebuild screening_holds in the exact pre-change shape (schema v8 without
    # the column: the column is additive and moves no stamp) with a live row.
    with closing(sqlite3.connect(state_db_path(tmp_path))) as db, db:
        db.execute("DROP TABLE screening_holds")
        db.execute(_PRE_CHANGE_HOLDS_DDL)
        db.execute(
            "INSERT INTO screening_holds VALUES (?,?,?,?,?)",
            (key, "bmsg_old", "provider_error", 123.0, 100.0),
        )
    columns = {r[1] for r in _rows(tmp_path, "PRAGMA table_info(screening_holds)")}
    assert "failure_class" not in columns

    reopened = Store(tmp_path)
    # Readers work on the old shape before any writer has run.
    assert reopened.screening_hold(owner, "bmsg_old") == {
        "hold_code": "provider_error",
        "retry_at": 123.0,
        "created_at": 100.0,
    }
    reopened.persist_hold(owner, "bmsg_new", "provider_error", failure_class="quota")

    columns = {r[1] for r in _rows(tmp_path, "PRAGMA table_info(screening_holds)")}
    assert "failure_class" in columns
    assert sorted(
        _rows(
            tmp_path, "SELECT message_id, hold_code, created_at, failure_class FROM screening_holds"
        )
    ) == [
        ("bmsg_new", "provider_error", pytest.approx(0.0, abs=1e12), "quota"),
        ("bmsg_old", "provider_error", 100.0, None),
    ]
    assert _rows(tmp_path, "SELECT value FROM schema_meta WHERE key = 'schema_version'") == [("8",)]
    # A re-code to a different reason drops the stale class; the age is kept.
    assert reopened.advance_hold_retry(owner, "bmsg_new", retry_at=999.0, hold_code="model_hold")
    assert _rows(
        tmp_path,
        "SELECT hold_code, failure_class FROM screening_holds WHERE message_id = ?",
        "bmsg_new",
    ) == [("model_hold", None)]


# -- remediation round 1 ------------------------------------------------------


def _policy_and_receipt(tmp_path: Path, owner: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    with closing(sqlite3.connect(state_db_path(tmp_path))) as db, db:
        db.row_factory = sqlite3.Row
        policy = db.execute(
            "SELECT * FROM screening_policy WHERE owner_key = ?", (_owner_key(owner),)
        ).fetchone()
        receipt = db.execute(
            "SELECT * FROM screening_receipts WHERE owner_key = ?", (_owner_key(owner),)
        ).fetchone()
    return dict(policy), dict(receipt)


def test_hop1_allow_is_actually_delivered_downstream(tmp_path, monkeypatch) -> None:
    """B1/S-3: a fallback hop's allow must survive EVERY downstream fence.

    Screening stopping at ``deliver`` proved nothing: the receipt said
    ``deepseek-flash`` while the published default stayed ``gpt-5.4``, and each
    fence compared the two for equality. This drives the real request-delivery
    stamp (``write_screened_request_delivery``, the wake hand-off), the envelope
    re-validation the receiving session runs (``verify_original_envelope_current``),
    the epoch re-attestation and the read slice's ``receipt_authority``.
    """

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"gpt-5.4": ("fail", 503), "deepseek-flash": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire)
    item = _item()
    item["message"]["type"] = "request"
    item["message"]["request"] = {"state": "pending"}

    result = _cycle(tmp_path, owner)
    assert result.disposition == "deliver" and result.receipt.model == "deepseek-flash"

    policy, receipt = _policy_and_receipt(tmp_path, owner)
    assert policy["default_model"] == "gpt-5.4"
    assert policy_serving_models(policy) == {"gpt-5.4", "deepseek-flash"}
    authority, damage, _ = receipt_authority(owner, policy, receipt)
    assert damage is None and authority is not None and authority["verdict"] == "allow"
    # The receipt is current: re-attestation has nothing to move, and it
    # matches by membership (it would return False on the pre-fix equality).
    assert store.reattest_receipt_epoch(owner, "bmsg_1") is False

    # The real stamp path, with a real held claim for the designated session.
    store.update_designated_session(owner, "sess_1")
    store.claim(owner, "bmsg_1", "sess_1", "tok-1", time.time() + 300)
    envelope = store.write_screened_request_delivery(
        owner,
        delivery_ref="dref_1",
        message_id="bmsg_1",
        designated_session="sess_1",
        display_digest="d" * 64,
        body_sha256=receipt["body_sha256"],
        claim_token="tok-1",
        request={
            "thread_id": "bth_1",
            "message_kind": "request",
            "request_state": "pending",
            "sender_account_id": "acc_sender1",
            "sender_endpoint_id": "bep_s",
            "recipient_account_id": owner.account_id,
            "recipient_endpoint_id": owner.endpoint_id,
        },
    )
    assert envelope["model"] == "deepseek-flash"
    assert store.verify_original_envelope_current(owner, envelope) == ("", "")
    assert _rows(tmp_path, "SELECT model FROM screened_request_deliveries") == [("deepseek-flash",)]


def test_a_model_outside_the_published_chain_is_still_stale(tmp_path) -> None:
    """The fence widened to the chain, not to anything: a receipt for a model the
    policy never published stays ``receipt_stale``; a legacy NULL means
    ``{default_model}`` only, and a damaged value never widens it."""

    store, owner = _setup(tmp_path)
    base = {"default_model": "gpt-5.4"}
    assert policy_serving_models(base) == {"gpt-5.4"}
    assert policy_serving_models({**base, "approved_serving": None}) == {"gpt-5.4"}
    assert policy_serving_models({**base, "approved_serving": "not json"}) == {"gpt-5.4"}
    assert policy_serving_models({**base, "approved_serving": '[["x"]]'}) == {"gpt-5.4"}
    chain = {**base, "approved_serving": '[["deepseek","deepseek-flash"],["openai","gpt-5.4"]]'}
    receipt = {
        "template_sha256": "t",
        "model": "qa-other",
        "admission_revision": "r",
        "policy_epoch": 1,
        "creator_generation": owner.enrollment_generation,
        "categories": "[]",
        "verdict": "allow",
    }
    policy = {**chain, "template_sha256": "t", "revision": "r", "epoch": 1}
    assert receipt_authority(owner, policy, receipt)[1] == "receipt_stale"
    assert receipt_authority(owner, policy, {**receipt, "model": "deepseek-flash"})[1] is None


def test_legacy_policy_table_gains_approved_serving_and_keeps_its_row(tmp_path) -> None:
    store, owner = _setup(tmp_path)
    with closing(sqlite3.connect(state_db_path(tmp_path))) as db, db:
        db.execute("DROP TABLE screening_policy")
        db.execute(
            "CREATE TABLE screening_policy (owner_key TEXT PRIMARY KEY, version TEXT NOT NULL, "
            "template_sha256 TEXT NOT NULL, default_model TEXT, revision TEXT NOT NULL, "
            "epoch INTEGER NOT NULL, accepted_at REAL NOT NULL)"
        )
        db.execute(
            "INSERT INTO screening_policy VALUES (?,?,?,?,?,?,?)",
            (_owner_key(owner), "v1", "t" * 64, "gpt-5.4", "rev-old", 4, 1.0),
        )
    reopened = Store(tmp_path)
    assert reopened.current_screening_policy(owner) == {
        "version": "v1",
        "template_sha256": "t" * 64,
        "default_model": "gpt-5.4",
        "revision": "rev-old",
        "epoch": 4,
        "approved_serving": None,
    }
    epoch = reopened.publish_screening_policy(
        owner,
        version="v1",
        template_sha256="t" * 64,
        default_model="gpt-5.4",
        revision="rev-new",
        expected_epoch=4,
        approved_serving=[("openai", "gpt-5.4"), ("deepseek", "deepseek-flash")],
    )
    assert epoch == 5
    assert _rows(tmp_path, "SELECT approved_serving FROM screening_policy") == [
        ('[["deepseek", "deepseek-flash"], ["openai", "gpt-5.4"]]',)
    ]


def test_editing_the_chain_advances_the_admission_revision(tmp_path, monkeypatch) -> None:
    """S-4: the chain in force (the reachable allowlist) is part of the authority."""

    store, owner = _setup(tmp_path)
    wire = _Wire({"gpt-5.4": ("reply", DELIVER), "deepseek-flash": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire)
    revisions = []
    for chain in (None, ["deepseek/deepseek-flash"], ["deepseek/deepseek-flash"], None):
        _config(tmp_path, chain=chain)
        _cycle(tmp_path, owner, message_id=f"bmsg_{len(revisions)}")
        revisions.append((store.current_screening_policy(owner) or {})["revision"])
    single, chained, same, back = revisions
    assert single != chained, "a newly reachable hop must advance the revision"
    assert chained == same, "an unchanged chain must not churn the revision"
    assert back == single, "a one-hop chain keeps the pre-chain revision byte-for-byte"


# -- S-1/S-2: advance only on failures a sender cannot cause -------------------


def test_input_refusal_400_on_hop0_holds_and_never_reaches_hop1(tmp_path, monkeypatch) -> None:
    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"gpt-5.4": ("fail", 400), "deepseek-flash": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire)

    result = _cycle(tmp_path, owner)

    assert result.disposition == "hold" and result.hold_code == "provider_error"
    assert [s["model"] for s in wire.sends] == ["gpt-5.4"]
    assert _rows(tmp_path, "SELECT 1 FROM screening_receipts") == []
    assert _rows(tmp_path, "SELECT failure_class FROM screening_holds") == [("other",)]


@pytest.mark.parametrize("status", [400, 403, 413, 422])
def test_sender_triggerable_statuses_stop_the_walk(tmp_path, monkeypatch, status) -> None:
    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"gpt-5.4": ("fail", status), "deepseek-flash": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire)
    assert _cycle(tmp_path, owner).disposition == "hold"
    assert [s["model"] for s in wire.sends] == ["gpt-5.4"]


@pytest.mark.parametrize("status", [401, 404, 429, 500, 501, 502, 503, 504, 529])
def test_route_failures_advance_to_hop1(tmp_path, monkeypatch, status) -> None:
    """A ROUTE failure advances: 404 included (PR #3632 review R1).

    404 is the one hard 4xx in this list, and it belongs here because no
    submission can make a provider report a missing model or route: the pinned
    pair is simply not deployable on this account, which is the owner's
    configuration, and a preference must never block the message.
    """

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"gpt-5.4": ("fail", status), "deepseek-flash": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire)
    result = _cycle(tmp_path, owner)
    assert result.disposition == "deliver" and result.receipt.model == "deepseek-flash"
    assert [s["model"] for s in wire.sends] == ["gpt-5.4", "deepseek-flash"]


def test_a_preferred_hop_500_fails_over_like_a_429(tmp_path, monkeypatch) -> None:
    """Operator rule (2026-11-17, PR #4212): a 5xx on the preferred hop moves to
    the fallback hops before any hold, exactly as a 429 does."""

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    for status in (429, 500):
        wire = _Wire({"gpt-5.4": ("fail", status), "deepseek-flash": ("reply", DELIVER)})
        _install_wire(monkeypatch, wire)
        result = _cycle(tmp_path, owner, message_id=f"bmsg_{status}")
        assert result.disposition == "deliver", status
        assert [s["model"] for s in wire.sends] == ["gpt-5.4", "deepseek-flash"], status


def test_guard_refusal_stops_the_walk(tmp_path, monkeypatch) -> None:
    """S-2: the wire guard's own fail-closed refusal (here: the hourly HTTP
    budget is refused at the send) is local authority, not provider weather — it holds
    with zero sends and is not retried on every hop."""

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"gpt-5.4": ("reply", DELIVER), "deepseek-flash": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire)
    from local_operator.team_bridge.store import StoreRefused

    def refuse(self: Store, *args: Any, **kwargs: Any) -> str:
        # The guard's per-send reservation refusing (the revoked-authority
        # class: owner moved / policy stale / budget spent at the send).
        raise StoreRefused("budget_exhausted", "spent")

    monkeypatch.setattr(Store, "reserve_screening_dispatch", refuse)

    result = _cycle(tmp_path, owner)

    assert result.disposition == "hold" and result.hold_code == "provider_error"
    assert wire.sends == []
    holds = _rows(tmp_path, "SELECT failure_class FROM screening_holds")
    assert holds == [("other",)], "one hop tried, not a chain_exhausted walk"


@pytest.mark.parametrize(
    ("stop_reason", "hold_code"), [("refusal", "model_refused"), ("length", "reply_truncated")]
)
def test_answered_refusal_through_the_chain_never_advances_the_breaker(
    tmp_path, monkeypatch, stop_reason: str, hold_code: str
) -> None:
    """#3195 through the SHIPPED chain composition: hop 0 completes its stream
    with a refusal (a hostile body provokes it) or a truncated reply. The walk
    stops on hop 0 (a weaker screener is never bought), the message holds under
    its answered code with the ``stream_refused`` class, and the account breaker
    is untouched, however many times it happens.

    Three things this loop now also proves: the ANSWER is content-addressed, so
    four screens of one body cost exactly one send; the breaker is still
    untouched; and every message keeps its own durable hold row.
    """

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"gpt-5.4": ("end", stop_reason), "deepseek-flash": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire)

    for index in range(4):
        result = _cycle(tmp_path, owner, message_id=f"bmsg_probe{index}")
        assert result.disposition == "hold" and result.hold_code == hold_code
    # ONE send for four cycles of the same body: an answered refusal is a MODEL
    # ANSWER, so it is cached under (body, template, model, revision, envelope)
    # and re-read rather than re-drawn. The #3195 property (a refusal must not
    # open the account breaker) used to be re-proved by drawing again each
    # time; it is now proved against a single draw.
    assert [s["model"] for s in wire.sends] == ["gpt-5.4"]
    assert store.screening_breaker_state(owner) is None
    assert set(_rows(tmp_path, "SELECT hold_code, failure_class FROM screening_holds")) == {
        (hold_code, "stream_refused")
    }


def test_stream_refusals_stop_the_walk_without_building_hop1() -> None:
    """Every _ScreeningStreamRefused holds (superseding review M1)."""

    hops = [
        DefaultSelection("openai", "gpt-5.4", build_model_spec("openai", "gpt-5.4")),
        DefaultSelection(
            "deepseek", "deepseek-flash", build_model_spec("deepseek", "deepseek-flash")
        ),
    ]
    for reason in (
        "images_unsupported",
        "error",
        "aborted",
        "missing_stop",
        "missing_end",
        "over_cap",
        "length",
        "refusal",
        "tool_use",
    ):
        built: list[str] = []

        class Hop:
            async def acall(self, prompt: str, *, default_model: str, **_: Any) -> Any:
                raise _ScreeningStreamRefused(reason)

        def build(hop: DefaultSelection, built: list[str] = built) -> Any:
            built.append(hop.model_id)
            return Hop()

        with pytest.raises(_ScreeningStreamRefused):
            asyncio.run(ScreenChainRunner(hops, build).acall("p", default_model="gpt-5.4"))
        assert built == ["gpt-5.4"], reason


def test_advance_classifier_reads_raw_types_never_prose() -> None:
    from local_operator.providers.auth_store import AuthStoreError
    from local_operator.team_bridge.model_boundary import (
        _scrub_wire_failure,
        _sender_cannot_cause,
    )

    assert _sender_cannot_cause(httpx.ConnectError("x"))
    assert _sender_cannot_cause(httpx.ReadTimeout("x"))
    assert _sender_cannot_cause(asyncio.TimeoutError())
    assert _sender_cannot_cause(AuthStoreError("refresh failed"))
    assert _sender_cannot_cause(ProviderError(503, "x"))
    assert _sender_cannot_cause(ProviderError(429, "x"))
    assert _sender_cannot_cause(ProviderError(401, "x", auth_error=True))
    # 404 is a ROUTE fact on its own (PR #3632 review R1): the pair is not
    # served here, and no submission can make a provider say so.
    assert _sender_cannot_cause(ProviderError(404, "x"))
    # Operator rule 2026-11-17 (PR #4212): EVERY 5xx is the route being down.
    for status in (500, 501, 599):
        assert _sender_cannot_cause(ProviderError(status, "x")), status
    # ...unless its raw text names a content verdict (one-way, S-1).
    assert not _sender_cannot_cause(ProviderError(500, "Output flagged by moderation"))
    for status in (400, 403, 413, 422):
        assert not _sender_cannot_cause(ProviderError(status, "x")), status
    assert not _sender_cannot_cause(RuntimeError("503 timeout quota"))
    assert not _sender_cannot_cause(ProviderError(None, "upstream 503 timed out"))
    assert not _sender_cannot_cause(
        ProviderError(409, "x", kind="request", request_sent=False, fail_closed=True)
    )
    # The scrubber carries the raw decision as a typed flag across the scrub.
    assert getattr(_scrub_wire_failure(ProviderError(503, "x")), "tb_screen_advance") is True
    assert getattr(_scrub_wire_failure(ProviderError(400, "x")), "tb_screen_advance") is False


def test_store_clamps_failure_class_to_the_closed_set(tmp_path) -> None:
    store, owner = _setup(tmp_path)
    store.persist_hold(owner, "bmsg_a", "provider_error", failure_class="VENDOR PROSE")
    store.persist_hold(owner, "bmsg_b", "provider_error", failure_class="quota")
    store.persist_hold(owner, "bmsg_c", "model_hold")
    assert sorted(_rows(tmp_path, "SELECT message_id, failure_class FROM screening_holds")) == [
        ("bmsg_a", "other"),
        ("bmsg_b", "quota"),
        ("bmsg_c", None),
    ]


# -- remediation round 2 (review M2 / security S-5, review m3) -----------------


class _BodyWire(_Wire):
    """A hop 0 that fails with a SPECIFIC provider body (the vendor's own words)."""

    def __init__(self, status: int, body: str) -> None:
        super().__init__({"deepseek-flash": ("reply", DELIVER)})
        self.status, self.body = status, body

    def handler(self, request: httpx.Request) -> httpx.Response:
        import json

        payload = json.loads(request.content or b"{}")
        if payload.get("canary") and payload["model"] == "gpt-5.4":
            # Canary probes fail hop 0 here too (an unconditionally sick hop),
            # but stay in ``canary_sends`` like ``_Wire`` so ``wire.sends`` keeps
            # measuring only the message's walk.
            self.canary_sends.append(payload)
            return httpx.Response(self.status, json={"error": {"message": self.body}})
        if payload["model"] == "gpt-5.4":
            self.sends.append(payload)
            return httpx.Response(self.status, json={"error": {"message": self.body}})
        return super().handler(request)


def _install_body_wire(monkeypatch: pytest.MonkeyPatch, wire: _BodyWire) -> None:
    """As ``_install_wire``, but the vendor client raises with the BODY's text,
    the way a real client surfaces a provider's error message."""

    _install_wire(monkeypatch, wire)
    original = ProviderError.__init__

    def with_body(self: ProviderError, status: Any, message: str, **kwargs: Any) -> None:
        if message == VENDOR_CANARY and status == wire.status:
            message = wire.body
        original(self, status, message, **kwargs)

    monkeypatch.setattr(ProviderError, "__init__", with_body)


@pytest.mark.parametrize(
    "status, body",
    [
        (
            403,
            "anthropic/claude-3.5-sonnet requires moderation on Anthropic. Your input was "
            'flagged for "misc". No credits were charged.',
        ),
        (403, "Request blocked by guardrail: prompt-injection"),
        (502, "Output data may contain inappropriate content."),
        (503, "content_policy_violation: the response was flagged by moderation"),
    ],
)
def test_content_verdicts_on_route_statuses_hold_with_zero_hop1_sends(
    tmp_path, monkeypatch, status, body
) -> None:
    """M2/S-5: a provider's CONTENT verdict carried on 403 (OpenRouter
    moderation / guardrail) or on a relayed gateway status (Alibaba's output
    filter on 502) must hold — falling over would let crafted content buy a
    different screener."""

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _BodyWire(status, body)
    _install_body_wire(monkeypatch, wire)

    result = _cycle(tmp_path, owner)

    assert result.disposition == "hold" and result.hold_code == "provider_error"
    assert [s["model"] for s in wire.sends] == ["gpt-5.4"], "hop 1 must never be sent"
    assert _rows(tmp_path, "SELECT 1 FROM screening_receipts") == []


@pytest.mark.parametrize(
    "status, body",
    [
        (401, "invalid x-api-key"),
        (502, "Bad gateway"),
        (503, "upstream connect error or disconnect/reset before headers"),
    ],
)
def test_plain_route_failures_still_advance(tmp_path, monkeypatch, status, body) -> None:
    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _BodyWire(status, body)
    _install_body_wire(monkeypatch, wire)

    result = _cycle(tmp_path, owner)

    assert result.disposition == "deliver" and result.receipt.model == "deepseek-flash"
    assert [s["model"] for s in wire.sends] == ["gpt-5.4", "deepseek-flash"]


def test_content_marker_only_ever_turns_advance_into_hold() -> None:
    from local_operator.team_bridge.model_boundary import _sender_cannot_cause

    # Holding statuses stay held whatever the text says.
    assert not _sender_cannot_cause(ProviderError(400, "rate limit timeout bad gateway"))
    assert not _sender_cannot_cause(ProviderError(403, "invalid api key"))
    assert not _sender_cannot_cause(ProviderError(403, "x", auth_error=True))
    # Advancing statuses hold on a marker, case-insensitively.
    assert _sender_cannot_cause(ProviderError(502, "Bad gateway"))
    assert not _sender_cannot_cause(ProviderError(502, "INAPPROPRIATE CONTENT"))
    # 401 and 429 are credential/quota facts: no marker can apply to them.
    assert _sender_cannot_cause(ProviderError(401, "flagged"))
    assert _sender_cannot_cause(ProviderError(429, "x"))


def test_damaged_serving_set_is_repaired_by_the_next_cycle(tmp_path, monkeypatch) -> None:
    """m3: a damaged ``approved_serving`` fails closed (fallback allows hold as
    stale) — the next cycle must republish it rather than leave it damaged."""

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    _install_wire(monkeypatch, _Wire({"gpt-5.4": ("reply", HOLD)}))
    _cycle(tmp_path, owner, message_id="bmsg_1")
    good = _rows(tmp_path, "SELECT approved_serving, epoch FROM screening_policy")
    assert good[0][0] == '[["deepseek", "deepseek-flash"], ["openai", "gpt-5.4"]]'
    with closing(sqlite3.connect(state_db_path(tmp_path))) as db, db:
        db.execute("UPDATE screening_policy SET approved_serving = 'junk'")

    _cycle(tmp_path, owner, message_id="bmsg_2")

    repaired = _rows(tmp_path, "SELECT approved_serving, epoch FROM screening_policy")
    assert repaired[0][0] == good[0][0]
    assert repaired[0][1] == good[0][1] + 1
    # An undamaged row is NOT republished (no epoch churn per cycle).
    _cycle(tmp_path, owner, message_id="bmsg_3")
    assert _rows(tmp_path, "SELECT epoch FROM screening_policy") == [(repaired[0][1],)]


# -- 0.93.3 LIVE DEFECT: a PRE-WIRE credential refusal must advance -----------
#
# MEASURED (this machine, 2026-10-30): all five ``anthropic:oauth`` credentials
# sat inside the auth store's block window. The connector made ONE screening
# dispatch, hop 0 refused while BUILDING the request (no byte sent), the
# breaker advanced, and 29 messages parked while usable hops sat behind hop 0.
# The refusal is a status-less ``ProviderError(kind="quota")``, so
# ``_sender_cannot_cause`` (which needs a status or typed transport
# provenance) said "hold" for a failure no sender can cause: no content was
# ever sent. These tests pin the distinction that fixes it — the guard's own
# SEND COUNT, not whether the error carried a status.

_PRE_CHANGE_BREAKER_DDL = """
CREATE TABLE screening_breaker (
    account_scope TEXT PRIMARY KEY,
    failures INTEGER NOT NULL,
    open_until REAL NOT NULL,
    updated_at REAL NOT NULL
)
"""


def _blocked_credential() -> "ProviderError":
    """The EXACT live failure, from the production factory.

    Built through ``_no_credential_error`` rather than by hand, so this suite
    fails if the real refusal ever stops being a status-less ``kind="quota"``
    (the shape ``_sender_cannot_cause`` cannot see) or stops carrying the
    emitter's pre-dispatch marker the walk reads.
    """

    from local_operator.providers.auth_store import StoredCredential
    from local_operator.providers.failover import (
        PREWIRE_REFUSAL_ATTR,
        _no_credential_error,
    )

    class BlockedStore:
        """An auth store whose only anthropic row is inside its block window."""

        def list_credentials(self, provider: str) -> list[StoredCredential]:
            return [
                StoredCredential(id=1, provider=provider, credential_type="oauth", data={}),
            ]

    error = _no_credential_error(BlockedStore(), "anthropic")  # type: ignore[arg-type]
    assert error.status is None and error.kind == "quota" and error.request_sent is False
    assert getattr(error, PREWIRE_REFUSAL_ATTR, False) is True
    return error


def test_prewire_quota_refusal_advances_to_hop1_and_serves(tmp_path, monkeypatch) -> None:
    """(a) The LIVE shape: hop 0's credential is unusable before any send, and
    the refusal is raised by the FAILOVER LAYER above the guard.

    ``failover=`` is the difference that matters (B1, PR #3212): production
    answers the hop from the credential cascade and breaks before the guarded
    client is called, so ``wire.guard_entries == []`` is the assertion that
    this test exercises the layering the incident took."""

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"deepseek-flash": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire, failover={"gpt-5.4": _blocked_credential()})

    result = _cycle(tmp_path, owner)

    assert result is not None and result.disposition == "deliver"
    assert result.receipt is not None and result.receipt.model == "deepseek-flash"
    # Hop 0 was refused by the failover layer BEFORE the guard; hop 1 served.
    assert wire.failover_entries == ["gpt-5.4"]
    assert wire.guard_entries == ["deepseek-flash"], "hop 0 must never reach the guard"
    assert [s["model"] for s in wire.sends] == ["deepseek-flash"]
    assert _rows(
        tmp_path,
        "SELECT model, verdict FROM screening_receipts WHERE owner_key = ? AND message_id = ?",
        _owner_key(owner),
        "bmsg_1",
    ) == [("deepseek-flash", "allow")]
    # A pre-wire refusal is weather on the ROUTE, not a screening failure.
    assert store.screening_breaker_state(owner) is None
    assert store.screening_hold(owner, "bmsg_1") is None


def test_failover_refusal_advances_and_a_wire_403_still_holds(tmp_path, monkeypatch) -> None:
    """(a2) BOTH halves from the same fake failover layer: hop 0 refused by the
    cascade (advances), hop 1 answering 403 THROUGH the wire (holds).

    The pair is the security property in one cycle: an emitter-stated
    pre-dispatch refusal leaves the walk free to try a usable hop, while a
    status the provider itself returned — how OpenRouter reports a moderation
    verdict — still parks the message."""

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"deepseek-flash": ("fail", 403)})
    _install_wire(monkeypatch, wire, failover={"gpt-5.4": _blocked_credential()})

    result = _cycle(tmp_path, owner)

    assert result is not None and result.disposition == "hold"
    assert result.hold_code == "provider_error"
    assert wire.failover_entries == ["gpt-5.4"]
    assert wire.guard_entries == ["deepseek-flash"]
    # Hop 1 was really sent and its 403 came from the provider: no hop 2 exists.
    assert [s["model"] for s in wire.sends] == ["deepseek-flash"]
    assert store.screening_hold(owner, "bmsg_1") is not None


def test_failover_refusal_without_a_configuration_advances(tmp_path, monkeypatch) -> None:
    """(b) M1: a hop whose provider has NO credential configured.

    The production factory emits it as ``kind="unknown"`` with
    ``request_sent=True`` (a claim left alone: another subsystem reads it for
    usage accounting), so neither the kind allow-list nor a send-count rule can
    see it. The emission site is the signal — the cascade saying "this hop
    cannot serve", before any byte."""

    from local_operator.providers.failover import (
        PREWIRE_REFUSAL_ATTR,
        _no_credential_error,
    )

    class UnconfiguredStore:
        def list_credentials(self, provider: str) -> list[Any]:
            return []

    refusal = _no_credential_error(UnconfiguredStore(), "anthropic")  # type: ignore[arg-type]
    assert refusal.kind == "unknown" and refusal.status is None
    assert getattr(refusal, PREWIRE_REFUSAL_ATTR, False) is True

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"deepseek-flash": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire, failover={"gpt-5.4": refusal})

    result = _cycle(tmp_path, owner)

    assert result.disposition == "deliver" and result.receipt.model == "deepseek-flash"
    assert wire.failover_entries == ["gpt-5.4"], "hop 0 was refused above the guard"
    assert wire.guard_entries == ["deepseek-flash"]
    assert store.screening_breaker_state(owner) is None


def test_failover_refusal_with_an_offline_credential_owner_advances(tmp_path, monkeypatch) -> None:
    """(b2) M1: the mesh branch — a borrowed credential whose owner device is
    offline. Also ``kind="unknown"``, and also the identical outcome if it
    parked every message behind usable hops."""

    from local_operator.providers.auth_store import StoredCredential
    from local_operator.providers.failover import (
        PREWIRE_REFUSAL_ATTR,
        _no_credential_error,
    )

    class MeshStore:
        """The mesh-aware store: one synthetic borrowed row plus its reason."""

        def no_credential_reason(self, provider: str) -> str:
            return (
                f"The credential for provider '{provider}' is borrowed from a device "
                "that is offline. Bring that device online to screen again."
            )

        def list_credentials(self, provider: str) -> list[StoredCredential]:
            return [
                StoredCredential(id=7, provider=provider, credential_type="oauth", data={}),
            ]

    refusal = _no_credential_error(MeshStore(), "anthropic")  # type: ignore[arg-type]
    assert refusal.kind == "unknown" and refusal.status is None and refusal.retryable is True
    assert getattr(refusal, PREWIRE_REFUSAL_ATTR, False) is True

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"deepseek-flash": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire, failover={"gpt-5.4": refusal})

    result = _cycle(tmp_path, owner)

    assert result.disposition == "deliver" and result.receipt.model == "deepseek-flash"
    assert wire.failover_entries == ["gpt-5.4"], "hop 0 was refused above the guard"
    assert wire.guard_entries == ["deepseek-flash"]
    assert store.screening_breaker_state(owner) is None


def test_prewire_auth_kind_advances_at_the_guard_seam() -> None:
    """(b3) NIT n2: the ``auth`` allow-list entry, named against its REAL shape.

    The production pre-dispatch ``auth`` emission is
    ``meta_muse_client._headers`` (``ProviderError(401, …, kind="auth",
    fail_closed=True)``), which carries a STATUS and therefore already advances
    through :func:`_sender_cannot_cause`. A status-less ``auth`` is what this
    predicate covers: a client refusing on its credential before dispatch with
    no status to report. Asserted on the predicate itself rather than through a
    fabricated cycle, so no hand-built error is pinned as production."""

    from local_operator.team_bridge.model_boundary import (
        _prewire_refusal_advances,
        _sender_cannot_cause,
    )

    prewire_auth = ProviderError(
        None, "credential unusable", retryable=True, kind="auth", request_sent=False
    )
    assert _sender_cannot_cause(prewire_auth) is False, "the status-less shape is why this exists"
    assert _prewire_refusal_advances(prewire_auth, sent=False) is True
    # The invariant: the SAME error after a physical send must hold.
    assert _prewire_refusal_advances(prewire_auth, sent=True) is False


def test_wire_403_still_holds_the_walk(tmp_path, monkeypatch) -> None:
    """(c) Unchanged: a 403 that REACHED the wire is how OpenRouter reports a
    moderation/guardrail verdict, so it holds (never falls over)."""

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"gpt-5.4": ("fail", 403), "deepseek-flash": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire)

    result = _cycle(tmp_path, owner)

    assert result.disposition == "hold" and result.hold_code == "provider_error"
    assert [s["model"] for s in wire.sends] == ["gpt-5.4"], "hop 1 must never be sent"


def test_wire_400_with_a_content_body_still_holds(tmp_path, monkeypatch) -> None:
    """(d) Unchanged: a content-filter 400 CREATED BY the body must hold."""

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _BodyWire(400, "content policy violation: input flagged by guardrail")
    _install_body_wire(monkeypatch, wire)

    result = _cycle(tmp_path, owner)

    assert result.disposition == "hold" and result.hold_code == "provider_error"
    assert [s["model"] for s in wire.sends] == ["gpt-5.4"], "hop 1 must never be sent"
    assert _rows(tmp_path, "SELECT failure_class FROM screening_holds") == [("other",)]


def test_wire_404_carrying_a_verdict_still_holds(tmp_path, monkeypatch) -> None:
    """The 404 ADVANCE IS ONE-WAY (PR #3632 review R1).

    A 404 advances because the route does not serve the pair, which no body can
    cause. When the same status nonetheless arrives with wording that NAMES a
    content verdict, the first provider has already refused the submission and
    the walk must hold (S-1) -- the marker check the gateway statuses already
    use applies here too, so a crafted body can never trade the marker for a
    fall-through.
    """

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _BodyWire(404, "blocked: content policy violation, input flagged by guardrail")
    _install_body_wire(monkeypatch, wire)

    result = _cycle(tmp_path, owner)

    assert result.disposition == "hold" and result.hold_code == "provider_error"
    assert [s["model"] for s in wire.sends] == ["gpt-5.4"], "hop 1 must never be sent"


def test_statusless_failure_after_a_send_still_holds(tmp_path, monkeypatch) -> None:
    """(e) THE GUARD ON THE FIX: the same status-less ``kind="quota"`` failure,
    but raised AFTER the request left the wire (an in-band error chunk a
    crafted body CAN steer) must still hold. Proves the branch keys on "was
    anything sent", not on "did the error carry a status"."""

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    # Hop 0 answers 200 (one real send), THEN the stream fails status-lessly —
    # the in-band-error shape failover classifies from provider text.
    wire = _Wire({"gpt-5.4": ("reply", HOLD), "deepseek-flash": ("reply", DELIVER)})
    after = ProviderError(None, "quota exceeded", retryable=True, kind="quota")
    _install_wire(monkeypatch, wire, postwire={"gpt-5.4": after})

    result = _cycle(tmp_path, owner)

    assert result.disposition == "hold" and result.hold_code == "provider_error"
    # The POST happened (one physical send) and hop 1 was never built.
    assert [s["model"] for s in wire.sends] == ["gpt-5.4"]
    assert _rows(tmp_path, "SELECT failure_class FROM screening_holds") == [("quota",)]


def test_old_breaker_table_gains_last_failure_class_and_keeps_its_row(tmp_path) -> None:
    """(f) migration: a ``screening_breaker`` that predates the column.

    ADDITIVE and nullable, so no schema stamp moves; an old-shape row reads
    NULL ("class unknown") — and crucially still reads as a BREAKER, because
    a missing column must never turn into "no breaker" (that would serve
    through an open one)."""

    store, owner = _setup(tmp_path)
    scope = store._account_scope(owner)
    with closing(sqlite3.connect(state_db_path(tmp_path))) as db, db:
        db.execute("DROP TABLE screening_breaker")
        db.execute(_PRE_CHANGE_BREAKER_DDL)
        db.execute("INSERT INTO screening_breaker VALUES (?,?,?,?)", (scope, 2, 1e12, 100.0))
    columns = {r[1] for r in _rows(tmp_path, "PRAGMA table_info(screening_breaker)")}
    assert "last_failure_class" not in columns

    reopened = Store(tmp_path)
    # A READ on the old shape works before any writer has touched it.
    state = reopened.screening_breaker_state(owner)
    assert state is not None and state["failures"] == 2 and state["last_failure_class"] is None
    # ...and the READ does not ALTER: the migration belongs to the write path,
    # so a read can never be the thing that needs the write lock (m1, #3212).
    columns = {r[1] for r in _rows(tmp_path, "PRAGMA table_info(screening_breaker)")}
    assert "last_failure_class" not in columns

    reopened.record_screening_failure(owner, failure_class="auth_unusable")

    columns = {r[1] for r in _rows(tmp_path, "PRAGMA table_info(screening_breaker)")}
    assert "last_failure_class" in columns
    state = reopened.screening_breaker_state(owner)
    assert state is not None and state["last_failure_class"] == "auth_unusable"
    assert _rows(tmp_path, "SELECT value FROM schema_meta WHERE key = 'schema_version'") == [("8",)]


def test_breaker_read_never_takes_the_write_lock(tmp_path, monkeypatch) -> None:
    """(g) m1: the breaker READ must not take the write lock.

    Step 7 of ``_screen_core`` reads the breaker on every screening cycle, and
    the first touch after an upgrade used to ``BEGIN IMMEDIATE`` there to run
    the ``ALTER`` — so a store a writer was holding escaped as
    ``StoreRefused("busy")`` instead of a hold, and the message waited for a
    later cycle with no row saying why. Asserted at the mechanism rather than by
    contending (a timing assertion passes or fails with the machine's load):
    ``_begin_write`` is replaced with a hard failure, so a read that reaches for
    the lock fails this test by name.
    """

    store, owner = _setup(tmp_path)
    scope = store._account_scope(owner)
    # The ONLY case that ever asked for the lock: a file with no column yet.
    with closing(sqlite3.connect(state_db_path(tmp_path))) as db, db:
        db.execute("DROP TABLE screening_breaker")
        db.execute(_PRE_CHANGE_BREAKER_DDL)
        db.execute("INSERT INTO screening_breaker VALUES (?,?,?,?)", (scope, 2, 1e12, 100.0))

    def _locked(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the breaker READ took the write lock")

    monkeypatch.setattr(Store, "_begin_write", staticmethod(_locked))

    state = Store(tmp_path).screening_breaker_state(owner)

    assert state is not None and state["failures"] == 2
    assert state["last_failure_class"] is None, "a pre-upgrade row is class-unknown, not absent"
    columns = {r[1] for r in _rows(tmp_path, "PRAGMA table_info(screening_breaker)")}
    assert "last_failure_class" not in columns, "the READ must not migrate the file either"


def test_prewire_marker_never_outranks_the_guard_send_count() -> None:
    """The invariant QA's flakiness report is about: ``sent`` wins.

    A refusal the EMITTER marked pre-wire must still hold once a physical send
    exists for that hop. Pinned here at the scrub, where the two provenances
    meet, because the failure mode — ``sent`` reading False for a request that
    actually went out — would let a wire 403 fall over to a weaker screener.
    """

    from local_operator.team_bridge.model_boundary import (
        _ADVANCE_ATTR,
        _scrub_wire_failure,
    )

    refusal = _blocked_credential()
    # Nothing dispatched: the emitter's marker is the whole answer.
    pre_wire = _scrub_wire_failure(refusal, sent=False)
    assert getattr(pre_wire, _ADVANCE_ATTR) is True
    # The SAME error after ONE physical send: the count wins, whatever the
    # emitter said, and the scrubbed copy carries no marker of its own.
    after_send = _scrub_wire_failure(refusal, sent=True)
    assert getattr(after_send, _ADVANCE_ATTR) is False


# -- (f) stage 2 dedupes by credential owner, not literal provider id ----------
#
# #343 code review ("Where to fold the login flavour") and #3572 remediation r2:
# a default on the ``anthropic-key`` login flavour serves the SAME model through
# the SAME credential as the preferred ``anthropic`` hop, so retrying it after
# that hop failed only re-spends a refusal. Order, the fallback set and the
# preferred pins are unchanged; only the duplicate is dropped.


def _real_table_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hosting: str, model: str, held: set[str]
) -> None:
    from local_operator.team_bridge import model_boundary

    # The REAL preferred table (the autouse rig never replaces it unless
    # ``_config`` runs), with exactly the credentials this test names.
    monkeypatch.setattr(model_boundary, "_credentialed_providers", lambda _config_dir: set(held))
    (tmp_path / "config.yml").write_text(
        "values:\n"
        f"  hosting: {hosting}\n"
        f"  model_name: {model}\n"
        "  retry:\n"
        "    modelFallback: true\n"
        "    fallbackChains:\n"
        "      default:\n"
        "        - openai/gpt-5.4\n"
    )


def test_a_login_flavour_default_is_not_screened_twice(tmp_path, monkeypatch) -> None:
    _real_table_config(tmp_path, monkeypatch, "anthropic-key", "claude-sonnet-5-5", {"anthropic"})
    hops = [(h.provider, h.model_id, h.preferred) for h in resolve_screening_chain(tmp_path)]
    assert hops == [
        ("anthropic", "claude-sonnet-5-5", True),
        ("anthropic", "claude-opus-5-5", True),
        # The ``anthropic-key`` default is gone; its fallback still follows.
        ("openai", "gpt-5.4", False),
    ]


def test_an_out_of_quota_preferred_model_falls_through_without_a_repeat(
    tmp_path, monkeypatch
) -> None:
    store, owner = _setup(tmp_path)
    _real_table_config(tmp_path, monkeypatch, "anthropic-key", "claude-sonnet-5-5", {"anthropic"})
    wire = _Wire(
        {
            "claude-sonnet-5-5": ("fail", 429),
            "claude-opus-5-5": ("fail", 429),
            "gpt-5.4": ("reply", DELIVER),
        }
    )
    _install_wire(monkeypatch, wire)

    result = _cycle(tmp_path, owner)

    assert result is not None and result.disposition == "deliver"
    assert result.receipt.model == "gpt-5.4"
    assert [(s["provider"], s["model"]) for s in wire.sends] == [
        ("anthropic", "claude-sonnet-5-5"),
        ("anthropic", "claude-opus-5-5"),
        ("openai", "gpt-5.4"),
    ]


def test_a_user_with_no_anthropic_account_is_screened_by_their_default(
    tmp_path, monkeypatch
) -> None:
    """Operator directive: the preferred pin never blocks a receiver without Anthropic.

    A regression guard for the dedupe above: nothing credentialed for the
    preferred stage, so the default (and its fallback) carry screening alone.
    """

    store, owner = _setup(tmp_path)
    _real_table_config(tmp_path, monkeypatch, "deepseek", "deepseek-flash", {"deepseek", "openai"})
    assert [(h.provider, h.model_id) for h in resolve_screening_chain(tmp_path)] == [
        ("deepseek", "deepseek-flash"),
        ("openai", "gpt-5.4"),
    ]
    wire = _Wire({"deepseek-flash": ("reply", DELIVER), "gpt-5.4": ("reply", HOLD)})
    _install_wire(monkeypatch, wire)

    result = _cycle(tmp_path, owner)

    assert result is not None and result.disposition == "deliver"
    assert result.receipt.model == "deepseek-flash"
    assert [(s["provider"], s["model"]) for s in wire.sends] == [("deepseek", "deepseek-flash")]


# -- (g) the dedupe folds a flavour only onto the SAME credential (#3604 S-1) --
#
# ``credential_provider_id`` names where stored rows live; the env tier reads
# the literal id. ``anthropic-key`` reads ``ANTHROPIC_API_KEY`` while
# ``anthropic`` prefers ``ANTHROPIC_OAUTH_TOKEN``, so with both exported the
# flavour is a DIFFERENT credential and must stay in the chain: dropping it
# held a message the receiver had a working (metered) key for.


class _ProviderWire(_Wire):
    """A wire scripted per ``(provider, model)``: one model id, two credentials."""

    def __init__(self, script: dict[tuple[str, str], Any]) -> None:
        super().__init__({})
        self.by_pair = script

    def handler(self, request: httpx.Request) -> httpx.Response:
        import json

        payload = json.loads(request.content or b"{}")
        self.sends.append(payload)
        action = self.by_pair[(payload["provider"], payload["model"])]
        if action[0] == "fail":
            return httpx.Response(action[1], json={"error": VENDOR_CANARY})
        return httpx.Response(200, json={"text": action[1]})


def _no_store_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator.providers import registry

    monkeypatch.setattr(registry, "provider_secret_value", lambda *_a, **_k: None)


def test_a_flavour_on_a_different_env_credential_is_kept_and_screens(tmp_path, monkeypatch) -> None:
    store, owner = _setup(tmp_path)
    _no_store_rows(monkeypatch)
    # Markers built by concatenation so no literal secret-shaped string exists.
    monkeypatch.setenv("ANTHROPIC_OAUTH_TOKEN", "zz" + "plan-token" + "zz")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "zz" + "metered-key" + "zz")
    from local_operator.team_bridge import model_boundary

    monkeypatch.setattr(model_boundary, "_credentialed_providers", lambda _d: {"anthropic"})
    (tmp_path / "config.yml").write_text(
        "values:\n  hosting: anthropic-key\n  model_name: claude-sonnet-5-5\n"
    )
    hops = [(h.provider, h.model_id, h.preferred) for h in resolve_screening_chain(tmp_path)]
    assert hops == [
        ("anthropic", "claude-sonnet-5-5", True),
        ("anthropic", "claude-opus-5-5", True),
        # KEPT: it runs on ANTHROPIC_API_KEY, not the plan token that just 429'd.
        ("anthropic-key", "claude-sonnet-5-5", False),
    ]
    wire = _ProviderWire(
        {
            ("anthropic", "claude-sonnet-5-5"): ("fail", 429),
            ("anthropic", "claude-opus-5-5"): ("fail", 429),
            ("anthropic-key", "claude-sonnet-5-5"): ("reply", DELIVER),
        }
    )
    _install_wire(monkeypatch, wire)

    result = _cycle(tmp_path, owner)

    assert result is not None and result.disposition == "deliver"
    assert [(s["provider"], s["model"]) for s in wire.sends] == [
        ("anthropic", "claude-sonnet-5-5"),
        ("anthropic", "claude-opus-5-5"),
        ("anthropic-key", "claude-sonnet-5-5"),
    ]


def test_a_flavour_on_the_shared_stored_row_is_still_deduped(tmp_path, monkeypatch) -> None:
    """A real ``auth.db`` row under ``anthropic`` and no env leg: one credential.

    Both ids resolve that row (stored tiers are keyed by the storage id), so the
    ``anthropic-key`` default would only re-spend the refusal and is dropped.
    """

    from local_operator.providers.auth_store import AuthStore

    _no_store_rows(monkeypatch)
    auth = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        auth.upsert_credential(
            "anthropic-key", {"type": "api_key", "key": "zz" + "row" + "zz", "source": "login"}
        )
        stored = {row.provider for row in auth.list_credentials("anthropic-key")}
    finally:
        auth.close()
    assert stored == {"anthropic"}
    _real_table_config(tmp_path, monkeypatch, "anthropic-key", "claude-sonnet-5-5", {"anthropic"})
    assert [(h.provider, h.model_id) for h in resolve_screening_chain(tmp_path)] == [
        ("anthropic", "claude-sonnet-5-5"),
        ("anthropic", "claude-opus-5-5"),
        ("openai", "gpt-5.4"),
    ]


def test_every_aliased_flavour_folds_only_onto_an_identical_credential(
    tmp_path, monkeypatch
) -> None:
    """Registry-wide: a fold is a claim that both ids resolve the SAME value.

    Every ``store_credentials_as`` flavour is checked against its owner under
    several environments (everything exported, nothing, and each variable
    alone) and with provider-class store rows present or absent. Whenever
    ``credential_source_id`` folds, ``provider_env_key`` -- the cascade's own
    env tier -- must return byte-identical values for both ids, so a future
    flavour with a diverging leg cannot be folded silently.
    """

    from local_operator.providers import registry

    flavours = [
        d.id for d in registry.PROVIDER_REGISTRY if registry.credential_provider_id(d.id) != d.id
    ]
    assert "anthropic-key" in flavours and len(flavours) >= 8
    names: set[str] = {"ANTHROPIC_OAUTH_TOKEN", "ANTHROPIC_API_KEY"}
    for pid in flavours + [registry.credential_provider_id(f) for f in flavours]:
        names.update(registry.credential_file_names(pid))
        names.update(registry.env_key_names(pid))
    markers = {name: "zz" + name.lower() + "zz" for name in sorted(names)}
    environments = [set(names), set()] + [{name} for name in sorted(names)]

    folded_when_all_set: set[str] = set()
    for rows in (False, True):
        store_value = (lambda env_key, **_k: "row-" + markers.get(env_key, "")) if rows else None
        monkeypatch.setattr(
            registry, "provider_secret_value", store_value or (lambda *_a, **_k: None)
        )
        for exported in environments:
            for name in names:
                monkeypatch.delenv(name, raising=False)
            for name in exported:
                monkeypatch.setenv(name, markers[name])
            for flavour in flavours:
                owner = registry.credential_provider_id(flavour)
                if registry.credential_source_id(flavour, base=tmp_path) != owner:
                    continue
                assert registry.provider_env_key(
                    flavour, base=tmp_path
                ) == registry.provider_env_key(owner, base=tmp_path), (flavour, exported, rows)
                if exported == names and not rows:
                    folded_when_all_set.add(flavour)
    # The pair this guards: with both Anthropic variables set it is NOT one credential.
    assert "anthropic-key" not in folded_when_all_set
    assert folded_when_all_set == set(flavours) - {"anthropic-key"}


def _aged_config(tmp_path: Path, *, chain: list[str]) -> None:
    """``_config`` plus the owner-review exit at a 30-minute threshold."""

    _config(tmp_path, chain=chain)
    with (tmp_path / "config.yml").open("a", encoding="utf-8") as handle:
        handle.write(
            "  team_bridge:\n    enabled: true\n    review_held: true\n"
            "    screening_hold_review_after_minutes: 30\n"
        )


@pytest.mark.parametrize("benign_traffic", [True, False], ids=["poisoned", "outage"])
def test_a_message_specific_5xx_never_ages_while_others_screen(
    tmp_path, monkeypatch, benign_traffic
) -> None:
    """PR #4212 round 2, S-6 (the security probe's vector).

    One message draws a bare 500 on EVERY hop — each 5xx fails over, so the walk
    exhausts the chain exactly as an outage does — while ordinary traffic on the
    same route screens fine. That failure is the message's own: it must never
    become an unscreened Deliver item (stays held, logged once). The control is
    a real outage (no message screens): it still converts, as before.
    """

    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])
    store, owner = _setup(tmp_path)
    _aged_config(tmp_path, chain=["deepseek/deepseek-flash"])
    down = {"gpt-5.4": ("fail", 500), "deepseek-flash": ("fail", 500)}
    up = {"gpt-5.4": ("reply", DELIVER), "deepseek-flash": ("reply", DELIVER)}
    wire = _Wire(dict(down))
    _install_wire(monkeypatch, wire)
    t0 = now[0]
    for step, minutes in enumerate((0, 16, 31, 180)):
        now[0] = t0 + minutes * 60
        wire.script = dict(down)
        result = _cycle(tmp_path, owner, message_id="bmsg_poison")
        if minutes < 30:
            assert result.hold_code != "model_hold", (minutes, result.hold_code)
            assert store.work_scope_decision(owner, "bmsg_poison") is None
        elif benign_traffic:
            # ``screening_failed`` review code: never delivered unscreened,
            # owner Deliver re-screens once via S-8 and Discard is offered.
            assert result.hold_code == "screening_failed", (minutes, result.hold_code)
            decision = store.work_scope_decision(owner, "bmsg_poison")
            assert decision is not None and decision["hold_code"] == "screening_failed"
        else:
            assert result.hold_code == "model_hold"
            decision = store.work_scope_decision(owner, "bmsg_poison")
            assert decision is not None and decision["screener_model"] == ""
        assert result.disposition == "hold"
        if benign_traffic:
            now[0] += 60
            wire.script = dict(up)
            benign = _cycle(
                tmp_path, owner, message_id=f"bmsg_benign{step}", body=f"ordinary note {step}"
            )
            assert benign.disposition == "deliver"
    # Both hops were really tried for the poisoned message (failover kept).
    assert {"gpt-5.4", "deepseek-flash"} <= {s["model"] for s in wire.sends}


@pytest.mark.parametrize(
    "text",
    [
        "Request blocked by content filter",
        "SAFETY: prohibited content",
        "Content Exists Risk",
        "data_inspection_failed",
        "Your request violates our usage policy",
        "flagged as harmful",
    ],
)
def test_a_content_verdict_5xx_stops_the_walk(tmp_path, monkeypatch, text) -> None:
    """S-7: provider content-verdict wordings on a 5xx stop at hop 0, never fail over."""

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"gpt-5.4": ("fail", 500), "deepseek-flash": ("reply", DELIVER)})
    original = wire.handler

    def handler(request: httpx.Request) -> httpx.Response:
        response = original(request)
        if response.status_code == 500:
            return httpx.Response(500, json={"error": {"message": text}})
        return response

    wire.handler = handler  # type: ignore[method-assign]
    _install_wire(monkeypatch, wire)
    result = _cycle(tmp_path, owner)
    assert result.disposition == "hold"
    assert [s["model"] for s in wire.sends] == ["gpt-5.4"]


def test_a_verdict_past_the_message_cap_still_stops_the_walk() -> None:
    """S-7: the marker is matched on the FULL body, before the 500-char cap, so an
    upstream echoing the input ahead of its verdict cannot push it out of view."""

    from local_operator.providers import clients
    from local_operator.team_bridge import model_boundary

    body = {"error": {"message": "x" * 2000 + " Output flagged by moderation"}}
    response = httpx.Response(500, json=body, request=httpx.Request("POST", "https://h/v1"))
    with pytest.raises(ProviderError) as raised:
        clients.raise_for_status(response)
    failure = raised.value
    assert "flagged" not in str(getattr(failure, "message", ""))  # the cap cut it off
    assert failure.content_verdict_seen is True
    assert model_boundary._sender_cannot_cause(failure) is False


@pytest.mark.parametrize(
    "text",
    [
        "Error parsing harmony output (openai_harmony)",
        "pharmacy-region gateway unavailable",
        "connection blocked by egress policy",
        "duplicate key value violates unique constraint",
        "unavailable for safety maintenance",
    ],
)
def test_outage_wording_that_resembles_a_verdict_still_fails_over(
    tmp_path, monkeypatch, text
) -> None:
    """S-12 / m2 (round 3): the verdict markers are word-bounded, so ordinary
    outage wording that merely CONTAINS a stem ("harm" in "harmony", "blocked" by
    an egress policy) still fails over to the next hop (operator rule)."""

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"gpt-5.4": ("fail", 503), "deepseek-flash": ("reply", DELIVER)})
    original = wire.handler

    def handler(request: httpx.Request) -> httpx.Response:
        response = original(request)
        if response.status_code == 503:
            return httpx.Response(503, json={"error": {"message": text}})
        return response

    wire.handler = handler  # type: ignore[method-assign]
    _install_wire(monkeypatch, wire)
    result = _cycle(tmp_path, owner)
    assert result.disposition == "deliver", text
    assert [s["model"] for s in wire.sends] == ["gpt-5.4", "deepseek-flash"]


def test_a_sender_pinned_breaker_never_yields_an_unscreened_deliver(tmp_path, monkeypatch) -> None:
    """S-9 (round 3), the security probe's P2 shape. Three crafted messages fail
    every hop (each 5xx fails over, so each exhausts the chain), and a benign
    message is always queued behind them. Before the canary that pinned the
    breaker: no success could ever be seen, and at +31 min every held message —
    the poison included — became a one-click unscreened Deliver. Now the content-
    free canary answers after the first exhaustion: the breaker clears, the benign
    message delivers, and the poison ends in an unscreened review hold (``model_hold``
    aged from the canary-disproved non-content route failure, Deliverable ONLY via
    S-8 re-screen first), NEVER delivered unscreened."""

    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])
    store, owner = _setup(tmp_path)
    _aged_config(tmp_path, chain=["deepseek/deepseek-flash"])
    down = {"gpt-5.4": ("fail", 500), "deepseek-flash": ("fail", 500)}
    up = {"gpt-5.4": ("reply", DELIVER), "deepseek-flash": ("reply", DELIVER)}
    wire = _Wire(dict(down))
    wire.canary_script = dict(up)  # the route is healthy; only the poison fails
    _install_wire(monkeypatch, wire)
    t0 = now[0]
    benign_done = False
    for minutes in (0, 1, 3, 7, 15, 31, 180):
        now[0] = t0 + minutes * 60
        wire.script = dict(down)
        for index in (1, 2, 3):
            result = _cycle(tmp_path, owner, message_id=f"bmsg_p{index}", body=f"poison {index}")
            assert result.disposition == "hold" and result.hold_code in (
                "screening_model_unavailable",
                "provider_error",
                "model_hold",
            ), (minutes, result.hold_code)
            assert store.receipt_for_message(owner, f"bmsg_p{index}") is None
            decision = store.work_scope_decision(owner, f"bmsg_p{index}")
            if decision is not None:
                assert decision["hold_code"] in ("model_hold", "screening_failed"), (
                    minutes,
                    decision,
                )
                assert decision["screener_model"] == "" and decision["screener_verdict"] == ""
        if not benign_done:
            wire.script = dict(up)
            benign = _cycle(tmp_path, owner, message_id="bmsg_b1", body="ordinary note")
            benign_done = benign.disposition == "deliver"
            assert store.work_scope_decision(owner, "bmsg_b1") is None
    assert benign_done, "the benign message was screened and delivered"
    assert wire.canary_sends, "the canary decided, not the absence of success"
    for index in (1, 2, 3):
        decision = store.work_scope_decision(owner, f"bmsg_p{index}")
        assert decision is not None and decision["hold_code"] == "model_hold"
        assert decision["screener_model"] == ""  # unscreened -> Deliver goes via S-8
        assert store.receipt_for_message(owner, f"bmsg_p{index}") is None


# -- write-once fix PR-2 (2026-11-24): failover + moved revision, end to end -----


def _request_item_cycle(tmp_path: Path, owner: Any) -> Any:
    raw = _consent_status(owner, {"version": "bridge_consent_v1", "text": "v1 consent"})
    verified = _scheduler.VerifiedStatus(_scheduler._VERIFIED_TOKEN, raw)
    item = _item(message_id="bmsg_1")
    item["message"]["type"] = "request"
    item["message"]["request"] = {"state": "pending"}

    async def fetch() -> Any:
        return verified

    return asyncio.run(
        _scheduler.run_screening_cycle(
            config_dir=tmp_path,
            owner=owner,
            items=[item],
            auth_store=None,
            status_fetcher=fetch,
        )
    )


def test_a_failover_allow_under_a_moved_revision_is_superseded_and_delivers(
    tmp_path, monkeypatch
) -> None:
    """The 27 stuck holds, reproduced through the real chain: hop 1 allowed
    under the chained policy's revision; the chain then changed (revision moved)
    and the re-screen is served by the default model. Before PR-2 the commit
    refused ``write_once_conflict`` (served model differs) and every later fence
    refused the stale revision; now the live allow supersedes the stale one and
    the request-delivery stamp and envelope re-validation both pass."""

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    _install_wire(
        monkeypatch, _Wire({"gpt-5.4": ("fail", 503), "deepseek-flash": ("reply", DELIVER)})
    )
    first = _request_item_cycle(tmp_path, owner)
    assert first.disposition == "deliver" and first.receipt.model == "deepseek-flash"
    _policy, prior = _policy_and_receipt(tmp_path, owner)

    _config(tmp_path, chain=None)  # the chain edit moves the admission revision
    wire = _Wire({"gpt-5.4": ("reply", DELIVER)})
    _install_wire(monkeypatch, wire)
    second = _request_item_cycle(tmp_path, owner)
    assert wire.guard_entries == ["gpt-5.4"]  # a real re-screen, one send
    assert second.disposition == "deliver" and second.receipt.model == "gpt-5.4"

    policy, head = _policy_and_receipt(tmp_path, owner)
    assert head["model"] == "gpt-5.4" and head["admission_revision"] == policy["revision"]
    assert prior["admission_revision"] != policy["revision"]
    history = _rows(
        tmp_path,
        "SELECT model, admission_revision, created_at, reason FROM screening_receipt_history",
    )
    assert history == [
        (
            "deepseek-flash",
            prior["admission_revision"],
            prior["created_at"],
            "live_allow_supersedes_stale_allow",
        )
    ]
    store.update_designated_session(owner, "sess_1")
    store.claim(owner, "bmsg_1", "sess_1", "tok-1", time.time() + 300)
    envelope = store.write_screened_request_delivery(
        owner,
        delivery_ref="dref_1",
        message_id="bmsg_1",
        designated_session="sess_1",
        display_digest="d" * 64,
        body_sha256=head["body_sha256"],
        claim_token="tok-1",
        request={
            "thread_id": "bth_1",
            "message_kind": "request",
            "request_state": "pending",
            "sender_account_id": "acc_sender1",
            "sender_endpoint_id": "bep_s",
            "recipient_account_id": owner.account_id,
            "recipient_endpoint_id": owner.endpoint_id,
        },
    )
    assert envelope["model"] == "gpt-5.4"
    assert store.verify_original_envelope_current(owner, envelope) == ("", "")


# -- S-9 non-advancing 403 livelock (non-cascade hop-0 refusal vs route outage) --


def _production_auth_403(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give wire 403s the exact ``clients.py`` fields (``kind='auth'``, ``auth_error=True``)."""

    original = ProviderError.__init__

    def with_auth403(self: ProviderError, status: Any, message: str, **kwargs: Any) -> None:
        if status == 403:
            kwargs["kind"] = "auth"
            kwargs["auth_error"] = True
        original(self, status, message, **kwargs)

    monkeypatch.setattr(ProviderError, "__init__", with_auth403)


def test_non_advancing_403s_with_healthy_canary_never_open_account_breaker(
    tmp_path, monkeypatch
) -> None:
    """The live livelock: S-1 stops a 403 on hop 0 (``tb_cascade_exhausted`` UNSET,
    ``tb_screen_advance`` False, ``kind='auth'``), so three sender-triggerable 403s
    used to open the ACCOUNT breaker and starve every innocent message behind
    ``breaker_open`` (re-tripped on each retry). Now the content-free canary
    decides: breaker stays closed, ONLY the crafted message holds ``screening_failed``
    (never delivered unscreened; at most two bounded auto re-screens then parked),
    hop 1 is NEVER invoked (S-1), and every innocent message screens and receipts.
    """

    from local_operator.team_bridge import hold_release as hr
    from local_operator.team_bridge import screening
    from local_operator.team_bridge.connector.loop import _pre_hub_hold_disposition
    from local_operator.team_bridge.store import delivery_hold_class

    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])
    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    _production_auth_403(monkeypatch)
    wire = _Wire({"gpt-5.4": ("fail", 403), "deepseek-flash": ("reply", DELIVER)})
    # The content-free canary answers on hop 0: the route itself is healthy.
    wire.canary_script = {"gpt-5.4": ("reply", DELIVER), "deepseek-flash": ("reply", DELIVER)}
    _install_wire(monkeypatch, wire)

    # Capture the exact failure shape reaching ScreenChainRunner's raise site.
    original_acall = ScreenChainRunner.acall
    non_canary_failures: list[tuple[Any, ...]] = []

    async def spy_acall(self: Any, prompt: str, *, default_model: str, images: Any = None) -> Any:
        try:
            return await original_acall(self, prompt, default_model=default_model, images=images)
        except Exception as failure:  # noqa: BLE001 - recorded, then re-raised unchanged
            if _CANARY_MARK not in prompt:
                non_canary_failures.append(
                    (
                        getattr(failure, "status", None),
                        getattr(failure, "kind", None),
                        getattr(failure, "auth_error", None),
                        getattr(failure, "tb_screen_advance", None),
                        getattr(failure, "tb_cascade_exhausted", False),
                    )
                )
            raise

    monkeypatch.setattr(ScreenChainRunner, "acall", spy_acall)

    crafted_bodies: dict[str, str] = {}
    innocent_ids: list[str] = []
    # 8 crafted 403s (> BREAKER_THRESHOLD=3 and past multiple backoff rungs), with
    # innocent security advisories arriving BETWEEN them as well as after them.
    for index in range(8):
        mid = f"bmsg_craft{index}"
        body = f"crafted moderation probe {index}"
        crafted_bodies[mid] = body
        before_breaker_sends = len(wire.sends)
        wire.script = {"gpt-5.4": ("fail", 403), "deepseek-flash": ("reply", DELIVER)}
        result = _cycle(tmp_path, owner, message_id=mid, body=body)
        assert result.disposition == "hold" and result.hold_code == "screening_failed"
        assert result.hold_code in screening.HOLD_CODES
        assert result.retry_at is None and result.route_failure is False
        assert len(wire.sends) == before_breaker_sends + 1  # one hop-0 send, no retry walk
        breaker = store.screening_breaker_state(owner)
        assert breaker is None or float(breaker.get("open_until", 0)) <= now[0]
        if index in (2, 4, 6):
            imid = f"bmsg_mid_innocent{index}"
            wire.script = {"gpt-5.4": ("reply", DELIVER), "deepseek-flash": ("reply", DELIVER)}
            ir = _cycle(tmp_path, owner, message_id=imid, body=f"security advisory {index}")
            assert ir.disposition == "deliver" and ir.hold_code is None
            innocent_ids.append(imid)

    # 6+ innocent subsequent messages after all crafted failures have landed.
    wire.script = {"gpt-5.4": ("reply", DELIVER), "deepseek-flash": ("reply", DELIVER)}
    for index in range(6):
        imid = f"bmsg_after_innocent{index}"
        ir = _cycle(tmp_path, owner, message_id=imid, body=f"teammate update {index}")
        assert ir.disposition == "deliver"
        innocent_ids.append(imid)

    assert len(innocent_ids) == 9
    for imid in innocent_ids:
        receipt = store.receipt_for_message(owner, imid)
        assert receipt is not None and receipt["verdict"] == "allow", imid
        assert store.screening_hold(owner, imid) is None

    for mid in crafted_bodies:
        assert store.receipt_for_message(owner, mid) is None, f"never delivered: {mid}"
        hold = store.screening_hold(owner, mid)
        assert hold is not None and hold["hold_code"] == "screening_failed"
        assert delivery_hold_class(hold["hold_code"]) == "awaiting_review"
        rows = _rows(
            tmp_path,
            "SELECT hold_code, failure_class FROM screening_holds WHERE message_id = ?",
            mid,
        )
        # Closed failure class from SCREENING_FAILURE_CLASSES (never invented).
        assert rows == [("screening_failed", "auth_unusable")]
        decision = store.work_scope_decision(owner, mid)
        assert decision is not None and decision["hold_code"] == "screening_failed"
        # S-1 honest provenance + B4b safety: no screener named. Deliver is
        # offered now, but ALWAYS re-screens once via S-8 before any delivery.
        assert decision["screener_model"] == ""
        assert decision["screener_verdict"] == ""
        assert hr.deliver_refused(decision) is False

    # Exact production shape observed at the chain's raise site: hop 0 scrubbed
    # 403 with kind='auth', auth_error=True, _ADVANCE_ATTR False, cascade UNSET.
    assert non_canary_failures
    assert set(non_canary_failures) == {(403, "auth", True, False, False)}
    assert len(non_canary_failures) == len(crafted_bodies)
    # S-1: hop 1 (the weaker/other screener) was NEVER invoked for the 403s.
    assert all(s["model"] == "gpt-5.4" for s in wire.sends)
    assert "deepseek-flash" not in [s["model"] for s in wire.sends]
    # The canary really probed (first failure) and never recorded an outage.
    assert wire.canary_sends
    evidence = store.screening_route_evidence(owner)
    assert evidence["canary_failed_at"] is None and evidence["success_at"] is not None

    # Bounded automatic re-screen instead of infinite retry or permanent dead
    # letter: keep the vendor 403-ing non-canary sends (canary healthy), so each
    # re-screen still draws a content refusal. At most TWO lifetime re-screens
    # >=10 min apart, then ZERO model calls on direct re-screens and parked by
    # the pre-hub pass (never delivered unscreened, breaker stays closed).
    now[0] += 3 * 3600
    wire.script = {"gpt-5.4": ("fail", 403), "deepseek-flash": ("reply", DELIVER)}
    wire.canary_script = {"gpt-5.4": ("reply", DELIVER), "deepseek-flash": ("reply", DELIVER)}
    sends_before = len(wire.sends)
    for mid, body in crafted_bodies.items():
        again = _cycle(tmp_path, owner, message_id=mid, body=body)
        assert again.disposition == "hold" and again.hold_code == "screening_failed"
    assert len(wire.sends) == sends_before + len(crafted_bodies)  # slot 1 once each

    # Inside the 10-minute gap: decision row replayed with ZERO model calls.
    calls_after_slot1 = len(wire.sends)
    for mid, body in crafted_bodies.items():
        again = _cycle(tmp_path, owner, message_id=mid, body=body)
        assert again.disposition == "hold" and again.hold_code == "screening_failed"
    assert len(wire.sends) == calls_after_slot1

    # Past 10 min: slot 2 fires ONCE per message, then never again.
    now[0] += 601
    for mid, body in crafted_bodies.items():
        again = _cycle(tmp_path, owner, message_id=mid, body=body)
        assert again.disposition == "hold" and again.hold_code == "screening_failed"
    assert len(wire.sends) == calls_after_slot1 + len(crafted_bodies)
    calls_after_slot2 = len(wire.sends)
    now[0] += 3600
    for mid, body in crafted_bodies.items():
        again = _cycle(tmp_path, owner, message_id=mid, body=body)
        assert again.disposition == "hold" and again.hold_code == "screening_failed"
    assert len(wire.sends) == calls_after_slot2

    for mid in crafted_bodies:
        assert store.receipt_for_message(owner, mid) is None
        hold_row = store.screening_hold(owner, mid)
        assert hold_row is not None and hold_row["hold_code"] == "screening_failed"
    assert store.screening_breaker_state(owner) is None

    due = store.due_screening_holds(owner, now=now[0], limit=50)
    crafted_due = [r for r in due if r["message_id"] in crafted_bodies]
    remaining, outcomes = asyncio.run(
        _pre_hub_hold_disposition(
            store,
            owner,
            crafted_due,
            config_dir=tmp_path,
            access=None,
            auth_store=None,
            now=now[0],
        )
    )
    assert remaining == [] and all(o["action"] == "parked" for o in outcomes)
    assert crafted_due  # non-vacuous: due before parking (slots spent, NOT woken)
    due_after = store.due_screening_holds(owner, now=now[0], limit=50)
    assert all(r["message_id"] not in crafted_bodies for r in due_after)


def test_real_route_outage_still_opens_breaker_holds_open_and_retries(
    tmp_path, monkeypatch
) -> None:
    """S-6 fail-safe intact: item AND content-free canary fail on EVERY hop
    (``tb_cascade_exhausted`` on the canary failure too) -> ``canary_failed_at``
    recorded and ``breaker_open`` opens at ``BREAKER_THRESHOLD`` with no dispatch
    while open, and the held item retries once the cooldown elapses."""

    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])
    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    down = {"gpt-5.4": ("fail", 503), "deepseek-flash": ("fail", 503)}
    wire = _Wire(dict(down))  # canary_script None: canary meets the same outage
    _install_wire(monkeypatch, wire)

    for index in range(store.BREAKER_THRESHOLD):
        result = _cycle(tmp_path, owner, message_id=f"bmsg_out{index}", body=f"outage {index}")
        assert result.disposition == "hold" and result.hold_code == "screening_model_unavailable"
        breaker = store.screening_breaker_state(owner)
        assert breaker is not None and int(breaker["failures"]) == index + 1
        assert store.screening_route_evidence(owner)["canary_failed_at"] is not None
        # Real route failures still walk the chain (hop 1 WAS tried).
        assert "deepseek-flash" in [s["model"] for s in wire.sends]

    breaker = store.screening_breaker_state(owner)
    assert breaker is not None and float(breaker["open_until"]) > now[0]
    open_until = float(breaker["open_until"])

    # Even with the route recovered, ``breaker_open`` parks without dispatch and
    # records a due time on the hold row for the retry pass.
    wire.script = {"gpt-5.4": ("reply", DELIVER), "deepseek-flash": ("reply", DELIVER)}
    sends_before = len(wire.sends)
    parked = _cycle(tmp_path, owner, message_id="bmsg_during_outage", body="park me")
    assert parked.disposition == "hold" and parked.hold_code == "breaker_open"
    assert len(wire.sends) == sends_before
    assert float(parked.retry_at) == pytest.approx(open_until)
    assert all(
        r["message_id"] != "bmsg_during_outage"
        for r in store.due_screening_holds(owner, now=now[0], limit=10)
    )

    # Cooldown elapses: the held item becomes due and is retried on the route.
    now[0] = open_until + 1.0
    due = store.due_screening_holds(owner, now=now[0], limit=10)
    assert any(r["message_id"] == "bmsg_during_outage" for r in due)
    retried = _cycle(tmp_path, owner, message_id="bmsg_during_outage", body="park me")
    assert retried.disposition == "deliver"
    assert store.receipt_for_message(owner, "bmsg_during_outage") is not None


def test_route_canary_fresh_success_skips_probe_and_spares_breaker(tmp_path, monkeypatch) -> None:
    """Fresh ``success_at`` inside ``_ROUTE_CANARY_FRESH_S`` skips the probe, is
    treated as canary health for breaker accounting, and does NOT refresh its own
    timestamp (a failure burst cannot slide the freshness window open forever)."""

    from local_operator.team_bridge import screening

    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])
    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    wire = _Wire({"gpt-5.4": ("fail", 403), "deepseek-flash": ("reply", DELIVER)})
    wire.canary_script = {"gpt-5.4": ("reply", DELIVER)}
    _install_wire(monkeypatch, wire)

    store.record_screening_success(owner)

    # Pipeline: item fails non-advancing 403, canary skipped -> held as healthy.
    result = _cycle(tmp_path, owner, message_id="bmsg_fresh_ok", body="crafted body")
    assert result.disposition == "hold" and result.hold_code == "screening_failed"
    assert wire.canary_sends == [], "fresh success_at skipped the probe"
    assert store.screening_breaker_state(owner) is None

    # At +59 s the original stamp is still fresh (the skip did not re-stamp it),
    # at +61 s it is stale so a new probe IS dispatched and answers.
    calls: list[str] = []

    async def ok_runner(prompt: str, *, default_model: str) -> tuple[str, str]:
        calls.append(prompt)
        return DELIVER, "gpt-5.4"

    now[0] += 59
    assert (
        asyncio.run(screening._route_canary(store, owner, ok_runner, "gpt-5.4"))
        == screening._CANARY_HEALTHY
    )
    assert wire.canary_sends == [] and calls == []
    now[0] += 2
    assert (
        asyncio.run(screening._route_canary(store, owner, ok_runner, "gpt-5.4"))
        == screening._CANARY_HEALTHY
    )
    assert len(calls) == 1


def test_route_canary_fresh_outage_skips_probe_and_advances_breaker(tmp_path, monkeypatch) -> None:
    """Fresh ``canary_failed_at`` inside ``_ROUTE_CANARY_FRESH_S`` skips a new
    probe (even when a probe WOULD succeed) and advances the breaker as recent
    outage evidence; three such failures open ``breaker_open`` (S-6)."""

    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])
    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=["deepseek/deepseek-flash"])
    _production_auth_403(monkeypatch)
    wire = _Wire({"gpt-5.4": ("fail", 403), "deepseek-flash": ("reply", DELIVER)})
    wire.canary_script = {"gpt-5.4": ("reply", DELIVER)}  # a probe would succeed
    _install_wire(monkeypatch, wire)

    store.record_canary_failure(owner)
    for index in range(store.BREAKER_THRESHOLD):
        result = _cycle(tmp_path, owner, message_id=f"bmsg_fc{index}", body=f"crafted {index}")
        assert result.disposition == "hold" and result.hold_code == "provider_error"
        now[0] += 1  # stay well inside the 60 s freshness window
    assert wire.canary_sends == [], "fresh canary_failed_at skipped every probe"
    breaker = store.screening_breaker_state(owner)
    assert breaker is not None and int(breaker["failures"]) == store.BREAKER_THRESHOLD
    assert float(breaker["open_until"]) > now[0]

    # Newest-fresh-stamp rule when both timestamps sit in the window:
    # newer canary failure -> outage; newer success -> healthy.
    from local_operator.team_bridge import screening

    store.record_screening_success(owner)
    now[0] += 1
    store.record_canary_failure(owner)
    calls: list[str] = []

    async def ok_runner(prompt: str, *, default_model: str) -> tuple[str, str]:
        calls.append(prompt)
        return DELIVER, "gpt-5.4"

    assert (
        asyncio.run(screening._route_canary(store, owner, ok_runner, "gpt-5.4"))
        == screening._CANARY_OUTAGE
    )
    now[0] += 1
    store.record_screening_success(owner)
    assert (
        asyncio.run(screening._route_canary(store, owner, ok_runner, "gpt-5.4"))
        == screening._CANARY_HEALTHY
    )
    assert calls == [], "both skips used fresh evidence without probing"


def test_route_canary_inconclusive_falls_back_conservatively_and_reraises_cancel(
    tmp_path, monkeypatch
) -> None:
    """S-6 fail-safe on unknowns: local guard/non-provider defects, unevidenced
    ``('', None)`` probes, non-cascade canary refusals and ``StoreRefused`` on
    ``record_screening_success`` never spare the breaker; only ``CancelledError``
    propagates out of ``_route_canary``."""

    from local_operator.team_bridge import screening
    from local_operator.team_bridge.store import StoreRefused

    store, owner = _setup(tmp_path)
    _config(tmp_path, chain=None)

    # Raw non-provider local defects skip the probe; ProviderError, timeouts and
    # cascade-tagged failures probe.
    assert screening._can_route_canary_disambiguate(RuntimeError("local")) is False
    assert screening._can_route_canary_disambiguate(StoreRefused("busy", "x")) is False
    assert (
        screening._can_route_canary_disambiguate(
            ProviderError(403, "refused", kind="auth", auth_error=True)
        )
        is True
    )
    assert screening._can_route_canary_disambiguate(TimeoutError()) is True

    class RaisingRunner:
        def __init__(self, item_exc: BaseException, canary: Any) -> None:
            self.item_exc = item_exc
            self.canary = canary
            self.prompts: list[str] = []

        async def acall(self, prompt: str, *, default_model: str) -> Any:
            self.prompts.append(prompt)
            if _CANARY_MARK in prompt:
                if isinstance(self.canary, BaseException):
                    raise self.canary
                return self.canary
            raise self.item_exc

    # Non-cascade item failure + non-cascade canary failure -> inconclusive -> advance.
    r1 = RaisingRunner(
        ProviderError(403, "refused", kind="auth", auth_error=True),
        ProviderError(403, "refused", kind="auth", auth_error=True),
    )
    assert (
        asyncio.run(screening._route_canary(store, owner, r1, "qa/default-model"))
        == screening._CANARY_INCONCLUSIVE
    )
    # Unevidenced probe reply -> inconclusive.
    r2 = RaisingRunner(RuntimeError("local guard defect"), ("", None))
    assert (
        asyncio.run(screening._route_canary(store, owner, r2, "qa/default-model"))
        == screening._CANARY_INCONCLUSIVE
    )
    # record_screening_success refused -> inconclusive (breaker not cleared).
    r3 = RaisingRunner(RuntimeError("local defect"), (DELIVER, "qa/default-model"))

    def refused_success(*_args: Any, **_kwargs: Any) -> None:
        raise StoreRefused("busy", "locked")

    monkeypatch.setattr(store, "record_screening_success", refused_success)
    assert (
        asyncio.run(screening._route_canary(store, owner, r3, "qa/default-model"))
        == screening._CANARY_INCONCLUSIVE
    )
    # Missing runner / default model -> inconclusive.
    assert (
        asyncio.run(screening._route_canary(store, owner, None, "qa/default-model"))
        == screening._CANARY_INCONCLUSIVE
    )
    # CancelledError ALWAYS propagates (never swallowed by best-effort canary).
    r_cancel = RaisingRunner(RuntimeError("x"), asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(screening._route_canary(store, owner, r_cancel, "qa/default-model"))

    # Pipeline end-to-end: non-provider internal exception after send on item
    # AND on canary -> inconclusive -> conservative breaker advance to open.
    wire = _Wire({"gpt-5.4": ("reply", DELIVER)})
    defect = RuntimeError("non-provider internal defect")
    _install_wire(monkeypatch, wire, postwire={"gpt-5.4": defect})
    for index in range(store.BREAKER_THRESHOLD):
        out = _cycle(tmp_path, owner, message_id=f"bmsg_def{index}", body=f"defect {index}")
        assert out.disposition == "hold" and out.hold_code == "provider_error"
    breaker = store.screening_breaker_state(owner)
    assert breaker is not None and int(breaker["failures"]) == store.BREAKER_THRESHOLD
    assert float(breaker["open_until"]) > time.time()
