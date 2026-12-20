"""Radient Guard C4 work-only producers & v2 single-destination uploader tests.

Every upload test drives the REAL C4 work-only pipeline against a local HTTP
stand-in for agent-server:
  consent grant -> WorkScopeStore team selection -> bound work session ->
  session-scoped capture -> Finish local check -> GuardV2Queue (single
  destination) -> GuardProducers.tick() / WorkV2Uploader -> signed v2 wire.

Legacy v1 multi-org fan-out and install-level posture emission are disabled:
these tests explicitly pin zero posture emission, zero multi-org fan-out, and
zero migration/replay of legacy v1 outbox/activity rows.
"""

from __future__ import annotations

import base64
import datetime as dt
import json
import sqlite3
import threading
from collections.abc import Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from local_operator.clients.radient import RadientClient
from local_operator.guard import activity as act
from local_operator.guard import consent as C
from local_operator.guard import decisions as gd
from local_operator.guard import ingest, install_key
from local_operator.guard import posture as pst
from local_operator.guard import producers as P
from local_operator.guard import session_scope as SS
from local_operator.guard import v2_queue as Q
from local_operator.guard import work_runtime as WR
from local_operator.guard import work_scope as WS
from local_operator.guard.outbox import GuardOutbox
from local_operator.teams import TeamRegistry
from tests.unit.guard._prompt_login import synthetic_guard_login  # noqa: F401 - autouse

TENANT = "ten_acme"
TERMS = "sha256:" + "ab" * 32
ACCOUNT = "acct_member_1"
#: 2026-11-27 12:00 UTC (a Friday, ISO week 2026-W48).
NOW = dt.datetime(2026, 11, 27, 12, 0, tzinfo=dt.UTC).timestamp()
YESTERDAY = "2026-11-26"
TODAY = "2026-11-27"


# ---------------------------------------------------------------------------
# Stand-in server
# ---------------------------------------------------------------------------


class _Fixture:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.ingest_replies: list[tuple[int, dict[str, Any]]] = []
        self.grant_replies: list[tuple[int, dict[str, Any]]] = []
        self.lock = threading.Lock()
        self.base = ""

    def ingests(self) -> list[dict[str, Any]]:
        with self.lock:
            return [r for r in self.requests if r["path"] == "/v1/guard/ingest"]


def _handler(fx: _Fixture) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _reply(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length)) if length else None
            with fx.lock:
                fx.requests.append(
                    {
                        "path": self.path,
                        "body": body,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                    }
                )
            if self.path == "/v1/guard/consents":
                with fx.lock:
                    grant = fx.grant_replies.pop(0) if fx.grant_replies else None
                self._reply(*(grant or (201, {"result": {"kind": "started"}})))
            elif self.path == "/v1/guard/consents/revoke":
                self._reply(200, {"result": {"revoked_consents": 1}})
            elif self.path == "/v1/guard/ingest":
                with fx.lock:
                    reply = fx.ingest_replies.pop(0) if fx.ingest_replies else None
                assert body is not None
                batch = body["payload"]["batch_id"]
                if reply is None:
                    reply = (200, {"result": {"batch_id": batch, "accepted": 1}})
                elif reply[0] == 200:
                    reply[1]["result"].setdefault("batch_id", batch)
                self._reply(*reply)
            elif self.path == "/v1/guard/traces":
                with fx.lock:
                    reply = fx.ingest_replies.pop(0) if fx.ingest_replies else None
                if reply is None:
                    assert body is not None
                    batch = body["payload"]["batch_id"]
                    reply = (200, {"result": {"batch_id": batch, "accepted": 1}})
                self._reply(*reply)
            else:
                self._reply(404, {"code": "not_found", "error": "refused"})

        def do_GET(self) -> None:
            with fx.lock:
                fx.requests.append({"path": self.path, "body": None, "headers": {}})
            if self.path.startswith("/v1/guard/status?"):
                self._reply(200, {"result": {"status": "sharing"}})
            else:
                self._reply(404, {"code": "not_found", "error": "refused"})

    return Handler


@pytest.fixture
def fx() -> Iterator[_Fixture]:
    fixture = _Fixture()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(fixture))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    fixture.base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        yield fixture
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class MemoryKeyStore:
    name = "memory"

    def __init__(self) -> None:
        self.items: dict[str, str] = {}
        self.writes = 0

    def load(self, install_id: str) -> str | None:
        return self.items.get(install_id)

    def store(self, install_id: str, secret_hex: str) -> None:
        self.writes += 1
        self.items[install_id] = secret_hex

    def delete(self, install_id: str) -> None:
        self.items.pop(install_id, None)


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    config = tmp_path / "config"
    config.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    monkeypatch.setenv(install_key.BACKEND_ENV, "file")
    previous_sink = gd.set_decision_sink(None)
    previous_task = act.set_task_sink(None)
    yield config
    WR.discard_all_buffers(config)
    gd.set_decision_sink(previous_sink)
    act.set_task_sink(previous_task)


def _client(fx: _Fixture) -> RadientClient:
    return RadientClient(api_key=SecretStr("jwt-person"), base_url=fx.base)


def _offer_for(rev: int, scopes: list[str], tenant: str) -> C.ConsentOffer:
    return C.ConsentOffer.from_wire(
        {
            "tenant": tenant,
            "org_display_name": "Acme",
            "collection_rev": rev,
            "revocation_gen": 3,
            "scopes": scopes,
            "added_scopes": [],
            "rendered_terms_digest": TERMS,
            "reason": "new_org",
        }
    )


def _grant(
    root: Path,
    fx: _Fixture,
    store: MemoryKeyStore,
    scopes: list[str],
    rev: int = 1,
    tenant: str = TENANT,
) -> C.GuardConsentHost:
    host = C.GuardConsentHost(root, transport=_client(fx), key_store=store, mirror=False)
    host.offer(_offer_for(rev, scopes, tenant))
    if host.sticky(tenant):
        host.share_again(tenant)
        host.offer(_offer_for(rev, scopes, tenant))
    outcome = host.accept(tenant, rev, capability=True, signature=None, source="tui")
    assert outcome.status == "granted", outcome
    return host


@dataclass
class _Clock:
    now: float = NOW

    def __call__(self) -> float:
        return self.now


@dataclass
class _Rng:
    """Deterministic draws: pops values, then repeats the last."""

    values: list[float] = field(default_factory=lambda: [0.1])

    def __call__(self) -> float:
        return self.values.pop(0) if len(self.values) > 1 else self.values[0]


def _producers(root: Path, fx: _Fixture, store: MemoryKeyStore, **kw: Any) -> P.GuardProducers:
    calls = kw.pop("calls", None)
    account = kw.pop("account", ACCOUNT)

    def factory():
        if calls is not None:
            calls.append(1)
        return _client(fx), account

    return P.GuardProducers(
        root,
        transport_factory=factory,
        key_store=store,
        clock=kw.pop("clock", _Clock()),
        rng=kw.pop("rng", _Rng()),
        **kw,
    )


def _decision(day: str = YESTERDAY, outcome: str = "block") -> gd.GuardDecisionRecord:
    return gd.GuardDecisionRecord(outcome, gd.RULE_CLASS_DANGEROUS_DELETE, "shell", day=day)


def _files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def _make_team_and_session(
    root: Path,
    host: C.GuardConsentHost,
    *,
    tenant: str = TENANT,
    account: str = ACCOUNT,
    team_name: str = "work-team",
    session_id: str = "sess_1",
) -> tuple[str, int, str]:
    from local_operator.teams import TeamEditFields

    reg = TeamRegistry(root)
    existing = next((t for t in reg.list_teams() if t.name == team_name), None)
    team = existing or reg.create_team(TeamEditFields(name=team_name, description="work"))
    pol = WS.WorkScopeStore(root).set_selected_teams(account, tenant, [team.id])
    sdir = root / "sessions" / session_id
    sdir.mkdir(parents=True, exist_ok=True)
    install_id = host.enrolled_install_id()
    assert install_id is not None
    SS.bind_work_session(
        root,
        session_id,
        account_id=account,
        install_id=install_id,
        tenant_id=tenant,
        team_id=team.id,
        policy_gen=pol.policy_gen,
    )
    return team.id, pol.policy_gen, install_id


def _seeded(
    root: Path, fx: _Fixture, n: int = 1, *, tenant: str = TENANT, **kw: Any
) -> tuple[MemoryKeyStore, P.GuardProducers]:
    store = MemoryKeyStore()
    host = _grant(root, fx, store, ["decisions"], tenant=tenant)
    team_id, policy_gen, install_id = _make_team_and_session(root, host, tenant=tenant)
    assert SS.seal_work_session(root, "sess_1")
    Q.GuardV2Queue(root).promote(
        account_id=ACCOUNT,
        tenant_id=tenant,
        install_id=install_id,
        team_id=team_id,
        policy_gen=policy_gen,
        session_id="sess_1",
        decisions=[
            {
                "record_id": d.record_id,
                "schema": d.schema,
                "day": d.day,
                "outcome": d.outcome,
                "rule_class": d.rule_class,
                "tool_class": d.tool_class,
            }
            for d in (_decision() for _ in range(n))
        ],
    )
    producers = _producers(root, fx, store, **kw)
    return store, producers


# ---------------------------------------------------------------------------
# Zero cost without consent
# ---------------------------------------------------------------------------


def test_no_consent_store_means_no_file_no_call_no_sink(root: Path, fx: _Fixture) -> None:
    calls: list[int] = []
    producers = _producers(root, fx, MemoryKeyStore(), calls=calls)
    before = _files(root)
    for _ in range(3):
        report = producers.tick()
        assert report.skipped == "no_consent_store"
    assert _files(root) == before == []
    assert calls == [] and fx.requests == []
    assert gd.get_decision_sink() is gd.NOOP_SINK and act.get_task_sink() is None


# ---------------------------------------------------------------------------
# Work-only v2 decisions: signed, single-destination, idempotent, revoke stops
# ---------------------------------------------------------------------------


def test_live_consent_uploads_v2_decisions_signed_by_the_install_key(
    root: Path, fx: _Fixture
) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    store, producers = _seeded(root, fx, 1)
    report = producers.tick()
    assert report.sent == {"decisions": 1}
    assert isinstance(gd.get_decision_sink(), WR.WorkSessionDecisionSink)
    (req,) = fx.ingests()
    env = req["body"]
    payload = env["payload"]
    assert payload["tenant"] == TENANT and payload["collection_rev"] == 1
    assert payload["revocation_gen"] == 3 and payload["schema"] == "guard_batch_v2"
    assert "posture" not in payload
    assert set(payload) == {
        "schema",
        "tenant",
        "install_id",
        "batch_id",
        "collection_rev",
        "revocation_gen",
        "nonce",
        "ts",
        "decisions",
    }
    assert "origin" not in req["headers"]
    key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(next(iter(store.items.values()))))
    sig = base64.urlsafe_b64decode(env["signature"] + "==")
    key.public_key().verify(sig, b"radient-guard-batch-v2\x00" + C.canonical_json(payload))
    # Settled: never sent twice.
    producers.tick()
    assert len(fx.ingests()) == 1


def test_legacy_v1_outbox_rows_are_never_migrated_or_replayed_in_v2(
    root: Path, fx: _Fixture
) -> None:
    store = MemoryKeyStore()
    GuardOutbox(root).append(_decision())  # legacy v1 row
    _grant(root, fx, store, ["decisions"])
    producers = _producers(root, fx, store)
    producers.tick()
    assert fx.ingests() == []


def test_retry_reuses_the_batch_id_with_fresh_nonce(root: Path, fx: _Fixture) -> None:
    clock = _Clock()
    _, producers = _seeded(root, fx, clock=clock)
    fx.ingest_replies.append((503, {"code": "unavailable", "error": "try later"}))
    assert producers.tick().results == ["retry"]
    clock.now += 60
    assert producers.tick().results == ["accepted"]
    first, second = fx.ingests()
    assert first["body"]["payload"]["batch_id"] == second["body"]["payload"]["batch_id"]
    assert first["body"]["payload"]["nonce"] != second["body"]["payload"]["nonce"]


def test_revoke_pending_stops_uploads_and_drops_v2_queue(root: Path, fx: _Fixture) -> None:
    store, producers = _seeded(root, fx)
    host = C.GuardConsentHost(root, transport=None, key_store=store, mirror=False)
    host.revoke(TENANT)
    assert (host.consent(TENANT) or {}).get("state") == "revoke_pending"
    report = producers.tick()
    assert report.skipped == "no_live_consent" and fx.ingests() == []
    assert gd.get_decision_sink() is gd.NOOP_SINK


def test_server_revocation_refusal_records_a_console_revoke(root: Path, fx: _Fixture) -> None:
    store, producers = _seeded(root, fx)
    host = C.GuardConsentHost(root, transport=None, key_store=store, mirror=False)
    fx.ingest_replies.append((409, {"code": "guard_revocation_stale", "error": "revoked"}))
    assert producers.tick().results == ["revoked"]
    assert (host.consent(TENANT) or {}).get("state") == "revoked"
    assert host.sticky(TENANT) == C.STICKY_REVOKED
    assert Q.GuardV2Queue(root).pending_count() == 0
    producers.tick()
    assert len(fx.ingests()) == 1


def test_paused_consent_drops_v2_queue_and_sends_nothing(root: Path, fx: _Fixture) -> None:
    _, producers = _seeded(root, fx)
    fx.ingest_replies.append((403, {"code": "guard_org_not_on", "error": "off"}))
    assert producers.tick().results == ["paused"]
    assert Q.GuardV2Queue(root).pending_count() == 0
    producers.tick()
    assert len(fx.ingests()) == 1


# ---------------------------------------------------------------------------
# Posture: memo math stays intact; install-level posture emission is DISABLED
# ---------------------------------------------------------------------------


def test_memo_is_reused_on_value_return_and_drawn_only_for_a_new_value(root: Path) -> None:
    draws = _Rng([0.1, 0.9, 0.1])  # truthful, then lie, then (unused)
    memo = pst.PostureMemo(root, rng=draws)
    fact = pst.FACT_GUARDRAILS_ENABLED
    first = memo.bit(ACCOUNT, fact, pst.VALUE_RECOMMENDED)
    assert first == 1  # 0.1 < 0.75: truthful
    second = memo.bit(ACCOUNT, fact, pst.VALUE_OTHER)
    assert second == 1  # 0.9 >= 0.75: lie (flipped from 0)
    assert memo.bit(ACCOUNT, fact, pst.VALUE_RECOMMENDED) == first
    assert memo.bit(ACCOUNT, fact, pst.VALUE_OTHER) == second


def test_randomised_response_rate_is_p_three_quarters(root: Path) -> None:
    import random

    rng = random.Random(42)
    memo = pst.PostureMemo(root, rng=rng.random)
    truthful = sum(
        memo.bit(f"acct_{i}", pst.FACT_GUARDRAILS_ENABLED, pst.VALUE_RECOMMENDED) == 1
        for i in range(400)
    )
    assert 0.68 < truthful / 400 < 0.82


def test_posture_emission_is_disabled_in_work_only_v2_mode(root: Path, fx: _Fixture) -> None:
    store = MemoryKeyStore()
    _grant(root, fx, store, ["posture"])
    producers = _producers(root, fx, store)
    producers.tick()
    assert fx.ingests() == []
    with pytest.raises(ValueError, match="posture"):
        ingest.build_payload(
            tenant=TENANT,
            install_id="a" * 32,
            collection_rev=1,
            revocation_gen=0,
            ts=1,
            families={
                "posture": [
                    {
                        "schema": pst.POSTURE_SCHEMA,
                        "fact": pst.FACT_GUARDRAILS_ENABLED,
                        "bit": 1,
                        "week": "2026-W48",
                    }
                ]
            },
        )


# ---------------------------------------------------------------------------
# Task time: interval union & session-scoped sink
# ---------------------------------------------------------------------------


def test_interval_union_never_double_counts_nested_or_parallel_spans() -> None:
    spans = [(0, 100), (10, 20), (50, 150), (200, 210), (205, 209)]
    assert act.interval_union(spans) == [(0, 150), (200, 210)]
    assert act.active_seconds(spans) == 160
    assert act.active_seconds([]) == 0


@dataclass
class _Children:
    jobs: list[Any]

    def list(self) -> list[Any]:
        return self.jobs


@dataclass
class _Job:
    type: str = "task"
    status: str = "completed"
    agent_role: str | None = "coder"
    started_at: float | None = 1000.0
    settled_at: float | None = 1100.0
    child_jobs: Any = None


def test_task_record_uses_the_union_of_the_job_and_its_children() -> None:
    kids = _Children(
        [_Job(started_at=1050, settled_at=1500), _Job(started_at=1060, settled_at=1400)]
    )
    record = act.record_from_job(_Job(child_jobs=kids, settled_at=1100.0))
    assert record is not None
    assert record.active_duration_band == "5m_15m" and record.workflow_class == "coder"
    assert record.terminal_state == "done"
    assert set(record.wire()) == {
        "record_id",
        "schema",
        "day",
        "workflow_class",
        "terminal_state",
        "active_duration_band",
    }
    cancelled = act.record_from_job(_Job(status="cancelled", agent_role="my-secret-agent"))
    assert cancelled is not None and cancelled.active_duration_band is None
    assert cancelled.workflow_class == "other" and "active_duration_band" not in cancelled.wire()
    assert act.record_from_job(_Job(status="running")) is None
    assert act.record_from_job(_Job(type="bash")) is None


def test_task_sink_buffers_only_inside_bound_work_session_and_uploads_on_finish(
    root: Path, fx: _Fixture
) -> None:
    store = MemoryKeyStore()
    host = _grant(root, fx, store, ["task_time"])
    _make_team_and_session(root, host, session_id="sess_task")
    producers = _producers(root, fx, store)
    producers.tick()
    assert isinstance(act.get_task_sink(), WR.WorkSessionTaskSink)
    # Outside active bound session -> dropped!
    act.note_job_settled(_Job(settled_at=dt.datetime(2026, 11, 26, tzinfo=dt.UTC).timestamp()))
    assert WR.get_session_buffer(root, "sess_task") is None
    # Inside active bound session -> buffered and uploaded on Finish!
    with WR.active_work_session(root, "sess_task"):
        act.note_job_settled(_Job(settled_at=dt.datetime(2026, 11, 26, tzinfo=dt.UTC).timestamp()))
    status = WR.finish_work_session(
        root,
        "sess_task",
        messages=[{"role": "user", "text": "Fix the unit test failure"}],
        transport_factory=lambda: (_client(fx), ACCOUNT),
        key_store=store,
        clock=_Clock(),
        enable_loopback_llm=False,
    )
    assert status["share_state"] == "shared"
    (req,) = fx.ingests()
    assert list(req["body"]["payload"]["task_time"][0]) == [
        "record_id",
        "schema",
        "day",
        "workflow_class",
        "terminal_state",
        "active_duration_band",
    ]
    assert "decisions" not in req["body"]["payload"]


# ---------------------------------------------------------------------------
# Review cycles & friction / outbox / digest invariants
# ---------------------------------------------------------------------------


def _entry(
    state: str, passes: list[dict[str, Any]], key: str = "github.com/o/r#7"
) -> dict[str, Any]:
    return {"key": key, "state": state, "convention": {"pieces": {"comments": passes}}}


def _write_entry(root: Path, name: str, entry: dict[str, Any]) -> None:
    folder = root / "cache" / "code_requests" / "github.com"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(entry))


def test_review_adapter_counts_distinct_agent_rounds_once_per_change(root: Path) -> None:
    passes = [
        {"lane": "agent", "kind": "review", "round": 1},
        {"lane": "agent", "kind": "review", "round": 1},
        {"lane": "agent", "kind": "remediation", "round": 1},
        {"lane": "qa", "kind": "review", "round": 1},
        {"lane": "agent", "kind": "review", "round": 2},
    ]
    store = act.ActivityStore(root)
    _write_entry(root, "o%2Fr__7.json", _entry("open", passes))
    _write_entry(root, "o%2Fr__8.json", _entry("merged", passes, key="github.com/o/r#8"))
    assert store.scan_reviews(today=TODAY) == 0
    _write_entry(root, "o%2Fr__7.json", _entry("merged", passes))
    assert store.scan_reviews(today=TODAY) == 1
    assert store.scan_reviews(today=TODAY) == 0
    (row,) = store.pending_after("review_cycles", 0, before_day="9999-12-31")
    assert row[1]["rounds_band"] == "2" and row[1]["terminal_outcome"] == "merged"
    assert "o/r" not in json.dumps(row[1]) and "github" not in json.dumps(row[1])
    assert act.rounds_band(7) == "4_plus"


def test_parallel_review_scans_claim_the_same_change_once(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = act.ActivityStore(root), act.ActivityStore(root)
    passes = [{"lane": "agent", "kind": "review", "round": 1}]
    _write_entry(root, "x.json", _entry("open", passes))
    assert first.scan_reviews(today=TODAY) == 0
    _write_entry(root, "x.json", _entry("merged", passes))

    count_rounds = act.agent_rounds
    competing_results: list[int] = []

    def interleave(entry: Mapping[str, Any]) -> int:
        with monkeypatch.context() as nested:
            nested.setattr(act, "agent_rounds", count_rounds)
            competing_results.append(second.scan_reviews(today=TODAY))
        return count_rounds(entry)

    monkeypatch.setattr(act, "agent_rounds", interleave)
    first_result = first.scan_reviews(today=TODAY)
    assert (first_result, competing_results) == (0, [1])
    assert first.max_seq() == 1
    ((seq, row),) = first.pending_after(act.FAMILY_REVIEW, 0, before_day="9999-12-31")
    assert (seq, row["rounds_band"], row["terminal_outcome"]) == (1, "1", "merged")


def test_failed_review_insert_rolls_back_claim_and_sequence(root: Path) -> None:
    store = act.ActivityStore(root)
    passes = [{"lane": "agent", "kind": "review", "round": 1}]
    _write_entry(root, "x.json", _entry("open", passes))
    assert store.scan_reviews(today=TODAY) == 0
    _write_entry(root, "x.json", _entry("merged", passes))

    with closing(sqlite3.connect(store.path, isolation_level=None)) as conn:
        conn.execute(
            "CREATE TRIGGER fail_review_insert BEFORE INSERT ON records"
            " BEGIN SELECT RAISE(ABORT, 'review insert rejected'); END"
        )
        with pytest.raises(sqlite3.IntegrityError, match="review insert rejected"):
            store.scan_reviews(today=TODAY)
        mark = conn.execute("SELECT state, high_water FROM review_seen CROSS JOIN meta").fetchone()
        assert mark == ("tracking", 0)
        assert store.pending_after(act.FAMILY_REVIEW, 0, before_day="9999-12-31") == []
        conn.execute("DROP TRIGGER fail_review_insert")

    assert store.scan_reviews(today=TODAY) == 1
    assert store.scan_reviews(today=TODAY) == 0


def test_review_change_with_no_parsed_round_is_incomplete_not_zero(root: Path) -> None:
    store = act.ActivityStore(root)
    _write_entry(root, "x.json", _entry("open", []))
    store.scan_reviews(today=TODAY)
    _write_entry(root, "x.json", _entry("closed", []))
    assert store.scan_reviews(today=TODAY) == 0


def test_friction_counter_is_local_and_banded(root: Path) -> None:
    store = act.ActivityStore(root)
    for _ in range(7):
        store.count_block(gd.RULE_CLASS_CUSTOM, day=TODAY)
    assert store.friction(gd.RULE_CLASS_CUSTOM, today=dt.date(2026, 11, 27)) == "6_20"


def test_outbox_v1_migrates_and_seq_never_rewinds_after_prune(root: Path) -> None:
    outbox = GuardOutbox(root)
    outbox.path.parent.mkdir(parents=True)
    raw = sqlite3.connect(outbox.path)
    raw.execute(
        "CREATE TABLE decision_records (record_id TEXT PRIMARY KEY, schema TEXT NOT NULL,"
        " day TEXT NOT NULL, outcome TEXT NOT NULL, rule_class TEXT NOT NULL,"
        " tool_class TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'pending', seq INTEGER NOT NULL)"
    )
    rec = _decision()
    raw.execute(
        "INSERT INTO decision_records VALUES (?, ?, ?, ?, ?, ?, 'pending', 5)",
        (rec.record_id, rec.schema, rec.day, rec.outcome, rec.rule_class, rec.tool_class),
    )
    raw.execute("PRAGMA user_version = 1")
    raw.commit()
    raw.close()
    assert outbox.max_seq() == 5
    outbox.mark_sent([rec.record_id])
    outbox.prune()
    assert outbox.count() == 0
    outbox.append(_decision())
    assert outbox.max_seq() == 6
    assert outbox.pending_after(5, before_day="9999-12-31")[0][0] == 6


def test_builtin_policy_digest_pin_matches_the_shipped_default() -> None:
    assert pst._builtin_digest() == pst.BUILTIN_POLICY_SHA256


def test_ingest_payload_refuses_unknown_families_and_fields() -> None:
    def build(families: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        return ingest.build_payload(
            tenant=TENANT,
            install_id="a" * 32,
            collection_rev=1,
            revocation_gen=0,
            ts=1,
            families=families,
        )

    with pytest.raises(ValueError):
        build({"paths": [{"x": 1}]})
    with pytest.raises(ValueError):
        build({"decisions": [{"record_id": "r", "command": "rm -rf /"}]})


# ---------------------------------------------------------------------------
# Wire contract alignment & v2 batch handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "kind"),
    [
        ("guard_revocation_stale", "revoked"),
        ("guard_consent_not_live", "paused"),
        ("guard_binding_stale", "paused"),
        ("guard_device_unknown", "paused"),
        ("guard_device_revoked", "device_revoked"),
        ("guard_batch_too_large", "split"),
        ("guard_scope_not_consented", "drop"),
        ("guard_request_expired", "resign"),
        ("guard_replay", "drop"),
        ("guard_invalid_request", "drop"),
        ("guard_not_available", "unavailable"),
        ("guard_rate_limited", "retry"),
        ("guard_consent_revoked", "retry"),
        ("guard_settings_stale", "retry"),
        ("guard_namespace_reset", "retry"),
        ("day_closed", "retry"),
        ("guard_batch_stale", "retry"),
    ],
)
def test_classify_matches_the_a3_refusal_table(code: str, kind: str) -> None:
    assert ingest.classify(code) == kind


def test_family_caps_fit_a3s_per_batch_caps() -> None:
    a3 = {"decisions": 1024, "task_time": 256, "review_cycles": 64, "posture": 16}
    assert set(ingest.FAMILY_CAPS) == set(a3)
    assert all(ingest.FAMILY_CAPS[f] <= a3[f] for f in a3)


def test_per_record_day_closed_inside_the_200_is_retired_with_the_batch(
    root: Path, fx: _Fixture
) -> None:
    _, producers = _seeded(root, fx, 2)
    fx.ingest_replies.append(
        (
            200,
            {
                "result": {
                    "replayed": False,
                    "accepted": 1,
                    "refused_fields": [],
                    "decisions": {
                        "status": "accepted",
                        "accepted": 1,
                        "duplicate": 0,
                        "rejected": [{"ref": "r", "code": "guard_day_closed"}],
                    },
                }
            },
        )
    )
    assert producers.tick().results == ["accepted"]
    assert Q.GuardV2Queue(root).pending_count() == 0
    producers.tick()
    assert len(fx.ingests()) == 1


@pytest.mark.parametrize("code", ["guard_replay", "guard_scope_not_consented"])
def test_replay_and_whole_batch_scope_refusal_drop_without_retry(
    root: Path, fx: _Fixture, code: str
) -> None:
    clock = _Clock()
    _, producers = _seeded(root, fx, clock=clock)
    status = 409 if code == "guard_replay" else 403
    fx.ingest_replies.append((status, {"code": code, "error": "refused"}))
    assert producers.tick().results == ["drop"]
    producers.tick()
    assert len(fx.ingests()) == 1 and Q.GuardV2Queue(root).pending_count() == 0


def test_batch_too_large_is_split_and_sent_again_at_once(root: Path, fx: _Fixture) -> None:
    _, producers = _seeded(root, fx, 4)
    fx.ingest_replies.append((413, {"code": "guard_batch_too_large", "error": "big"}))
    assert producers.tick().results == ["split", "accepted", "accepted"]
    sizes = [len(r["body"]["payload"]["decisions"]) for r in fx.ingests()]
    assert sizes == [4, 2, 2]
    assert Q.GuardV2Queue(root).pending_count() == 0


def test_batch_too_large_at_one_record_is_dropped_not_looped(root: Path, fx: _Fixture) -> None:
    _, producers = _seeded(root, fx, 1)
    fx.ingest_replies.append((413, {"code": "guard_batch_too_large", "error": "big"}))
    assert producers.tick().results == ["split"]
    assert len(fx.ingests()) == 1 and Q.GuardV2Queue(root).pending_count() == 0


def test_request_expired_is_re_signed_once_with_the_current_clock(root: Path, fx: _Fixture) -> None:
    clock = _Clock()
    _, producers = _seeded(root, fx, clock=clock)
    fx.ingest_replies.append((400, {"code": "guard_request_expired", "error": "old"}))
    assert producers.tick().results == ["accepted"]
    first, second = fx.ingests()
    assert first["body"]["payload"]["batch_id"] == second["body"]["payload"]["batch_id"]
    assert first["body"]["payload"]["nonce"] != second["body"]["payload"]["nonce"]


def test_request_expired_twice_retries_instead_of_looping(root: Path, fx: _Fixture) -> None:
    clock = _Clock()
    _, producers = _seeded(root, fx, clock=clock)
    for _ in range(2):
        fx.ingest_replies.append((400, {"code": "guard_request_expired", "error": "old"}))
    assert producers.tick().results == ["retry"]
    assert len(fx.ingests()) == 2


def test_not_available_keeps_queue_without_looping(root: Path, fx: _Fixture) -> None:
    clock = _Clock()
    _, producers = _seeded(root, fx, clock=clock)
    fx.ingest_replies.append((404, {"code": "guard_not_available", "error": "off"}))
    assert producers.tick().results == ["unavailable"]
    assert len(fx.ingests()) == 1 and Q.GuardV2Queue(root).pending_count() == 1
    assert producers.tick().results == ["accepted"]


def _offer(rev: int = 1, reason: str = "new_device") -> C.ConsentOffer:
    return C.ConsentOffer.from_wire(
        {
            "tenant": TENANT,
            "org_display_name": "Acme",
            "collection_rev": rev,
            "revocation_gen": 3,
            "scopes": ["decisions"],
            "added_scopes": [],
            "rendered_terms_digest": TERMS,
            "reason": reason,
        }
    )


def _grant_envelopes(fx: _Fixture) -> list[dict[str, Any]]:
    with fx.lock:
        return [r["body"] for r in fx.requests if r["path"] == "/v1/guard/consents"]


def test_ingest_device_revoked_stops_retires_the_key_and_needs_a_fresh_accept(
    root: Path, fx: _Fixture
) -> None:
    store, producers = _seeded(root, fx)
    host = C.GuardConsentHost(root, transport=_client(fx), key_store=store, mirror=False)
    install_id = host.enrolled_install_id()
    assert install_id and store.writes == 1
    fx.ingest_replies.append((403, {"code": "guard_device_revoked", "error": "removed"}))
    assert producers.tick().results == ["device_revoked"]
    assert (host.consent(TENANT) or {}).get("state") == "device_revoked"
    assert host.sticky(TENANT) is None
    assert host.enrolled_install_id() is None and store.items == {} and store.writes == 1
    assert producers.tick().skipped == "no_live_consent"
    assert len(fx.ingests()) == 1 and Q.GuardV2Queue(root).pending_count() == 0
    assert host.offer(_offer()).status == "queued"
    assert store.writes == 1
    outcome = host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    assert outcome.status == "granted", outcome
    assert store.writes == 2 and host.install_id() == install_id
    first, again = _grant_envelopes(fx)
    assert "enroll" in again["payload"] and again["key_id"] != first["key_id"]


def test_grant_device_revoked_retires_the_key_and_leaves_the_prompt_answerable(
    root: Path, fx: _Fixture
) -> None:
    store = MemoryKeyStore()
    host = _grant(root, fx, store, ["decisions"])
    assert host.offer(_offer(rev=2, reason="reactivated")).status == "queued"
    fx.grant_replies.append((403, {"code": "guard_device_revoked", "error": "removed"}))
    outcome = host.accept(TENANT, 2, capability=True, signature=None, source="tui")
    assert (outcome.status, outcome.code) == ("failed", "guard_device_revoked")
    assert store.items == {} and host.enrolled_install_id() is None
    old, refused = _grant_envelopes(fx)
    assert "enroll" not in refused["payload"] and refused["key_id"] == old["key_id"]
    row = host.prompt(TENANT, 2)
    assert row is not None and row.state == C.PROMPT_PENDING
    outcome = host.accept(TENANT, 2, capability=True, signature=None, source="tui")
    assert outcome.status == "granted", outcome
    fresh = _grant_envelopes(fx)[-1]
    assert "enroll" in fresh["payload"] and fresh["key_id"] != old["key_id"]


def test_status_read_carries_the_install_id_once_one_exists(root: Path, fx: _Fixture) -> None:
    client = _client(fx)
    client.guard_status(TENANT)
    store = MemoryKeyStore()
    host = _grant(root, fx, store, ["decisions"])
    client.guard_status(TENANT, install_id=host.install_id())
    client.guard_status(TENANT, install_id=host.install_id(), offers=C.TYPED_OPTIONAL_OFFERS)
    with fx.lock:
        paths = [r["path"] for r in fx.requests if r["path"].startswith("/v1/guard/status")]
    # Neither an account read nor an install ID advertises processor support.
    # Pin the raw queries for an untyped client and the typed host separately.
    assert paths == [
        f"/v1/guard/status?tenant={TENANT}",
        f"/v1/guard/status?tenant={TENANT}&install_id={host.install_id()}",
        f"/v1/guard/status?tenant={TENANT}&install_id={host.install_id()}"
        "&offers=guard_work_safety_v1%2Cadvisory_processor%2Cguard_ai_review_v1",
    ]


@pytest.mark.asyncio
async def test_real_task_job_records_its_role_not_general(root: Path) -> None:
    import asyncio

    from local_operator.harness.jobs import AsyncJobManager

    store = act.ActivityStore(root)
    previous = act.set_task_sink(act.StoreTaskSink(store))
    try:
        manager = AsyncJobManager()
        gate = asyncio.Event()

        async def runner(job_id, signal, report_progress):
            await gate.wait()
            return "ok"

        ids = {}
        for role in ("coder", "reviewer", "my-secret-agent", "team:radientdev", None):
            job_id = manager.register("task", f"t-{role}", runner)
            job = manager.get(job_id)
            assert job is not None and job.agent_id is None
            job.agent_role = role
            ids[role] = job_id
        await asyncio.sleep(0)
        gate.set()
        for job_id in ids.values():
            await asyncio.wait_for(manager.settled_event(job_id).wait(), 5)
    finally:
        act.set_task_sink(previous)
    raw = sqlite3.connect(store.path)
    try:
        classes = sorted(
            json.loads(body)["workflow_class"]
            for (body,) in raw.execute("SELECT body FROM records").fetchall()
        )
    finally:
        raw.close()
    assert classes == ["coder", "general", "other", "other", "reviewer"]


def _bad_values() -> list[tuple[str, dict[str, Any]]]:
    good_task = {
        "record_id": "a" * 32,
        "schema": act.TASK_SCHEMA,
        "day": YESTERDAY,
        "workflow_class": "coder",
        "terminal_state": "done",
        "active_duration_band": "5m_15m",
    }
    good_dec = {
        "record_id": "b" * 32,
        "schema": gd.DECISION_SCHEMA,
        "day": YESTERDAY,
        "outcome": "block",
        "rule_class": "dangerous_delete",
        "tool_class": "shell",
    }
    good_rev = {
        "record_id": "c" * 32,
        "schema": act.REVIEW_SCHEMA,
        "day": YESTERDAY,
        "terminal_outcome": "merged",
        "rounds_band": "2",
        "source": "harness_code_requests",
    }
    out: list[tuple[str, dict[str, Any]]] = []
    for family, good, edits in (
        (
            "task_time",
            good_task,
            {
                "workflow_class": "/Users/damian/secret-repo",
                "day": "2026-11-26T10:11:12",
                "record_id": "not-hex",
                "active_duration_band": "forever",
                "terminal_state": ["done"],
                "schema": "x",
            },
        ),
        (
            "decisions",
            good_dec,
            {
                "outcome": "rm -rf /",
                "rule_class": "../etc",
                "tool_class": "ssh",
                "day": "yesterday",
                "record_id": "B" * 32,
            },
        ),
        (
            "review_cycles",
            good_rev,
            {
                "terminal_outcome": "pr title",
                "rounds_band": "9",
                "source": "github.com/o/r",
                "day": "2026-13-40",
            },
        ),
    ):
        out.append((family, dict(good)))
        for key, value in edits.items():
            out.append((family, {**good, key: value}))
    return out


def test_validate_record_checks_values_against_the_closed_grammar() -> None:
    results = [(family, rec, ingest.validate_record(family, rec)) for family, rec in _bad_values()]
    goods = [r for r in results if r[2]]
    assert len(goods) == 3  # decisions, task_time, review_cycles
    for family, rec, ok in results:
        if ok:
            continue
        with pytest.raises(ValueError, match="closed grammar"):
            ingest.build_payload(
                tenant=TENANT,
                install_id="a" * 32,
                collection_rev=1,
                revocation_gen=0,
                ts=1,
                families={family: [rec]},
            )
    done = {**_bad_values()[0][1]}
    assert not ingest.validate_record("task_time", {**done, "terminal_state": "cancelled"})
    assert ingest.validate_record(
        "task_time",
        {
            k: v
            for k, v in {**done, "terminal_state": "cancelled"}.items()
            if k != "active_duration_band"
        },
    )
    assert not ingest.validate_record(
        "task_time", {k: v for k, v in done.items() if k != "active_duration_band"}
    )


def test_a_tampered_v2_queue_row_is_never_signed_and_does_not_take_the_batch_with_it(
    root: Path, fx: _Fixture
) -> None:
    store = MemoryKeyStore()
    host = _grant(root, fx, store, ["task_time"])
    team_id, policy_gen, install_id = _make_team_and_session(root, host)
    assert SS.seal_work_session(root, "sess_1")
    t1 = act.TaskTimeRecord("coder", "done", "1m_5m", day=YESTERDAY)
    t2 = act.TaskTimeRecord("reviewer", "done", "5m_15m", day=YESTERDAY)
    queue = Q.GuardV2Queue(root)
    queue.promote(
        account_id=ACCOUNT,
        tenant_id=TENANT,
        install_id=install_id,
        team_id=team_id,
        policy_gen=policy_gen,
        session_id="sess_1",
        task_time=[t1.wire(), t2.wire()],
    )
    # Tamper first row directly in SQLite.
    conn = sqlite3.connect(queue.path)
    row_id, body = conn.execute(
        "SELECT id, body FROM queued_records ORDER BY id LIMIT 1"
    ).fetchone()
    tampered = json.loads(body)
    tampered["workflow_class"] = "/Users/damian/secret-repo"
    conn.execute("UPDATE queued_records SET body = ? WHERE id = ?", (json.dumps(tampered), row_id))
    conn.commit()
    conn.close()

    producers = _producers(root, fx, store)
    producers.tick()
    (req,) = fx.ingests()
    wire = json.dumps(req["body"])
    assert "secret-repo" not in wire
    assert len(req["body"]["payload"]["task_time"]) == 1
    producers.tick()
    assert len(fx.ingests()) == 1


def test_no_producers_file_is_created_without_a_live_consent(root: Path, fx: _Fixture) -> None:
    host = C.GuardConsentHost(root, transport=_client(fx), key_store=MemoryKeyStore(), mirror=False)
    host.offer(_offer_for(1, ["decisions"], TENANT))
    assert C.GuardConsentStore(root).exists()
    before = _files(root)
    producers = _producers(root, fx, MemoryKeyStore())
    for _ in range(3):
        assert producers.tick().skipped == "no_live_consent"
    assert _files(root) == before
    assert not P.producers_path(root).exists() and fx.requests == []


def test_different_bearer_account_never_sends_another_accounts_v2_queue(
    root: Path, fx: _Fixture
) -> None:
    store, _ = _seeded(root, fx)
    producers = _producers(root, fx, store, account="acct_other")
    report = producers.tick()
    assert fx.ingests() == []
    assert report.skipped == "empty_queue" or report.results == []


def test_close_never_waits_for_a_running_tick(root: Path, fx: _Fixture) -> None:
    store = MemoryKeyStore()
    _grant(root, fx, store, ["decisions"])
    producers = _producers(root, fx, store)
    producers.tick()
    assert isinstance(gd.get_decision_sink(), WR.WorkSessionDecisionSink)
    assert producers._lock.acquire(timeout=1)
    try:
        done = threading.Event()
        threading.Thread(target=lambda: (producers.close(), done.set()), daemon=True).start()
        assert done.wait(2), "close() blocked on the tick lock"
        assert gd.get_decision_sink() is gd.NOOP_SINK
    finally:
        producers._lock.release()
    producers.tick()
    assert gd.get_decision_sink() is gd.NOOP_SINK
