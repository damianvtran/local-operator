"""Comprehensive end-to-end verification for Radient Guard C4 Work-Only Launch.

Exercises REAL code paths (real local HTTP stand-in servers for both
``agent-server`` and loopback Ollama, real ``RadientClient``, real Ed25519
signature verification over every frozen domain prefix, real SQLite stores,
real FastAPI desktop router, real Starlette mobile relay twin, real Textual
``GuardWorkScreen``, real ``bulk_resume`` and desktop session routes):

* WS-1: Single-org isolation, 0-teams default, local-team move detach+discard,
  org-managed team provenance, deleted-team drift ``needs_reselect``, zero
  legacy v1 outbox/activity replay.
* WS-2: Temporary/kept-temporary/``.guard-private`` vetoes, Stage 1
  deterministic deny-biased detectors + zero prompt text in logs, Stage 2
  real loopback Ollama HTTP server + hard refusal of non-loopback URLs.
* WS-3: Durable atomic ``.guard-sealed`` read-only enforcement across reopen,
  desktop session message route (409), ``bulk_resume``, idempotent Finish, and
  ``continue_in_new_session`` zero-lineage fresh unshared root.
* WS-4: Pause/Resume serialized cutoff (fresh sessions only) and Guard Stop
  vs Work Pause distinction for deliberate settings-only reports.
* WS-5: ``trace_detail`` & ``admin_share`` admitted, real monotonic spans
  through ``_trace_recorder.py`` uploaded as ``guard_trace_v2`` (with 413
  split handling), ``guard_batch_v2`` refusing ``posture``.
* WS-6: Two-step signed settings-only report create+consume, real
  ``POST /v1/guard/insights-receipts``, attributed review cycles only inside
  bound work sessions, process-boundary sinks without ``server/app.py``, ALL
  9 frozen desktop routes + ALL 9 mobile relay twin routes, and TUI
  ``/guard work`` command & modal.
* G6: Live ``namespace_epoch`` read from ``GET /v1/guard/status``, propagated
  across grant/ingest/traces/reports, and epoch advance purging
  ``guard_v2_queue.sqlite3`` + bumping ``work_scope`` ``policy_gen`` while
  preserving ``posture_memo.sqlite3`` and sticky stops.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, TypedDict
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from fastapi import FastAPI
from pydantic import SecretStr
from starlette.testclient import TestClient

from local_operator.clients.radient import RadientClient
from local_operator.guard import _trace_recorder as tr
from local_operator.guard import activity as act
from local_operator.guard import consent as C
from local_operator.guard import decisions as gd
from local_operator.guard import ingest
from local_operator.guard import local_checker as LC
from local_operator.guard import outbox, posture, producers, reports
from local_operator.guard import session_scope as SS
from local_operator.guard import surface
from local_operator.guard import v2_queue as V2Q
from local_operator.guard import work_runtime as WR
from local_operator.guard import work_scope as WS
from local_operator.hub_sync import identity as hub_id
from local_operator.hub_sync import provenance as hub_prov
from local_operator.mobile import guard_relay
from local_operator.server.routes import desktop_guard as desktop_guard_routes
from local_operator.server.routes import desktop_sessions as desktop_sessions_routes
from local_operator.session import bulk_resume
from local_operator.session import temporary as temp_mod
from local_operator.teams import TeamEditFields, TeamRegistry
from local_operator.tui.widgets.guard_view import (
    GuardWorkScreen,
    format_work_status,
    parse_guard_work_command,
)
from tests.unit.guard._prompt_login import synthetic_guard_login  # noqa: F401 - autouse

ACCOUNT = "acct_c4_launch"
ORG_A = "tenant_org_a"
ORG_B = "tenant_org_b"
DESKTOP_BEARER = "desktop-test-bearer-c4-work-only"
RELAY_ORIGIN = "https://relay.example.test"
RELAY_COOKIE = "lop-mobile-session"
RELAY_COOKIE_VAL = "paired-cookie-c4"


class MemoryKeyStore:
    name = "memory"

    def __init__(self) -> None:
        self.items: dict[str, str] = {}

    def load(self, install_id: str) -> str | None:
        return self.items.get(install_id)

    def store(self, install_id: str, secret_hex: str) -> None:
        self.items[install_id] = secret_hex

    def delete(self, install_id: str) -> None:
        self.items.pop(install_id, None)


def _b64_decode(value: str) -> bytes:
    pad = "=" * ((4 - len(value) % 4) % 4)
    return base64.urlsafe_b64decode(value + pad)


def _verify_envelope(pub: Ed25519PublicKey, domain: bytes, envelope: dict[str, Any]) -> None:
    assert envelope["alg"] == "Ed25519"
    sig = _b64_decode(envelope["signature"])
    pub.verify(sig, domain + C.canonical_json(dict(envelope["payload"])))


# ---------------------------------------------------------------------------
# Real local HTTP stand-in for agent-server Guard v2 endpoints
# ---------------------------------------------------------------------------


class _OfferTemplate(TypedDict):
    # Legacy status omits the capability flag, not the required revocation generation.
    tenant: str
    org_display_name: str
    collection_rev: int
    revocation_gen: int
    scopes: list[str]
    added_scopes: list[str]
    rendered_terms_digest: str
    reason: str


class _GuardV2Server:
    """Real loopback Guard v2 server without observability write-wire enrichment."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.namespace_epoch: int | None = None
        # An offer template describes an enabled org. Its grant is live only for
        # the matching install and server epoch; keep the signed wire log separately.
        self.offers: dict[str, _OfferTemplate] = {}
        self.enrolled_keys: dict[str, Ed25519PublicKey] = {}
        self.grants: list[dict[str, Any]] = []
        self._grants_by_install: dict[tuple[int | None, str, str], dict[str, Any]] = {}
        self._revocation_gens: dict[tuple[int | None, str], int] = {}
        self.ingests: list[dict[str, Any]] = []
        self.traces: list[dict[str, Any]] = []
        self.report_actions: list[dict[str, Any]] = []
        self.report_consumes: list[dict[str, Any]] = []
        self.insights_requests: list[dict[str, Any]] = []
        self.revokes: list[dict[str, Any]] = []
        self.pending_actions: dict[str, dict[str, Any]] = {}
        self.trace_replies: list[tuple[int, dict[str, Any]]] = []
        self.report_deadline_override: Any = None
        self.report_epoch_override: Any = None
        self.insights_url_override: str | None = None
        self.on_report_action_created: Any = None
        self._action_seq = 0

        owner = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length else b"{}"
                return json.loads(raw.decode("utf-8"))

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlsplit(self.path)
                if parsed.path != "/v1/guard/status":
                    self._send(404, {"code": "not_found"})
                    return
                qs = parse_qs(parsed.query)
                tenant = (qs.get("tenant") or [""])[0]
                install_id = (qs.get("install_id") or [""])[0]
                with owner.lock:
                    epoch = owner.namespace_epoch
                    offer = owner.offers.get(tenant)
                    result: dict[str, Any] = {"status": "org_off"}
                    if offer is not None:
                        revocation_gen = owner._revocation_gens.get(
                            (epoch, tenant), offer["revocation_gen"]
                        )
                        granted_installs = {
                            bound_install
                            for (bound_epoch, bound_tenant, bound_install), grant in (
                                owner._grants_by_install.items()
                            )
                            if bound_epoch == epoch
                            and bound_tenant == tenant
                            and grant["collection_rev"] == offer["collection_rev"]
                            and grant["revocation_gen"] == revocation_gen
                            and set(offer["scopes"]).issubset(grant["scopes"])
                        }
                        # With no install_id the Go route answers for the account.
                        sharing = (
                            install_id in granted_installs if install_id else bool(granted_installs)
                        )
                        if sharing:
                            result["status"] = "sharing"
                        else:
                            prompt = {**offer, "revocation_gen": revocation_gen}
                            if granted_installs:
                                prompt["reason"] = "new_device"
                            result.update(status="consent_required", prompt=prompt)
                    if epoch is not None:
                        result["namespace_epoch"] = epoch
                # A valid status with no capability flag is the legacy wire signal.
                self._send(200, {"result": result})

            def do_POST(self) -> None:  # noqa: N802
                parsed = urlsplit(self.path)
                body = self._read_json()
                if parsed.path == "/v1/guard/consents":
                    payload = body["payload"]
                    # BLOCKER-3: agent-server GrantPayload rejects unknown fields
                    # (no namespace_epoch).
                    assert "namespace_epoch" not in payload
                    with owner.lock:
                        if "enroll" in payload:
                            pub_raw = _b64_decode(payload["enroll"]["public_key"])
                            pub = Ed25519PublicKey.from_public_bytes(pub_raw)
                            owner.enrolled_keys[payload["install_id"]] = pub
                        else:
                            pub = owner.enrolled_keys[payload["install_id"]]
                        _verify_envelope(pub, C.SIGNING_DOMAIN, body)
                        owner.grants.append(body)
                        destination = (
                            owner.namespace_epoch,
                            payload["tenant"],
                            payload["install_id"],
                        )
                        owner._grants_by_install[destination] = payload
                    self._send(200, {"result": {"kind": "started"}})
                    return

                if parsed.path == "/v1/guard/ingest":
                    payload = body["payload"]
                    assert payload["schema"] == "guard_batch_v2"
                    assert "posture" not in payload
                    with owner.lock:
                        pub = owner.enrolled_keys[payload["install_id"]]
                        _verify_envelope(pub, ingest.BATCH_SIGNING_DOMAIN, body)
                        owner.ingests.append(body)
                    self._send(
                        200,
                        {
                            "result": {
                                "batch_id": payload["batch_id"],
                                "replayed": False,
                                "accepted": True,
                                "refused_fields": [],
                            }
                        },
                    )
                    return

                if parsed.path == "/v1/guard/traces":
                    payload = body["payload"]
                    assert payload["schema"] == "guard_trace_v2"
                    with owner.lock:
                        pub = owner.enrolled_keys[payload["install_id"]]
                        _verify_envelope(pub, ingest.TRACE_SIGNING_DOMAIN, body)
                        if owner.trace_replies:
                            status, reply = owner.trace_replies.pop(0)
                            self._send(status, reply)
                            return
                        owner.traces.append(body)
                    self._send(
                        200,
                        {
                            "result": {
                                "batch_id": payload["batch_id"],
                                "accepted": len(payload["traces"]),
                                "rejected": [],
                            }
                        },
                    )
                    return

                if parsed.path == "/v1/guard/report-actions":
                    payload = body["payload"]
                    assert payload["schema"] == "guard_report_action_v2"
                    assert payload["origin"] == "settings_one_shot"
                    with owner.lock:
                        pub = owner.enrolled_keys[payload["install_id"]]
                        _verify_envelope(pub, ingest.REPORT_ACTION_SIGNING_DOMAIN, body)
                        owner.report_actions.append(body)
                        owner._action_seq += 1
                        aid = f"act_{owner._action_seq:04d}"
                        digest = f"sha256:{owner._action_seq:064x}"
                        deadline = (
                            owner.report_deadline_override
                            if owner.report_deadline_override is not None
                            else time.time() + 300.0
                        )
                        owner.pending_actions[aid] = {
                            "tenant": payload["tenant"],
                            "digest": digest,
                            "kind": payload["kind"],
                        }
                        epoch = (
                            owner.report_epoch_override
                            if owner.report_epoch_override is not None
                            else owner.namespace_epoch
                        )
                        hook = owner.on_report_action_created
                    if callable(hook):
                        hook()
                    resp: dict[str, Any] = {
                        "action_id": aid,
                        "digest": digest,
                        "confirm_deadline": deadline,
                    }
                    if epoch is not None:
                        resp["namespace_epoch"] = epoch
                    self._send(200, {"result": resp})
                    return

                if parsed.path == "/v1/guard/report-actions/consume":
                    payload = body["payload"]
                    assert payload["schema"] == "guard_report_consume_v2"
                    # BLOCKER-2: agent-server ConsumePayloadV2 uses DecodeStrict
                    # and has NO tenant key.
                    assert "tenant" not in payload
                    with owner.lock:
                        pub = owner.enrolled_keys[payload["install_id"]]
                        _verify_envelope(pub, ingest.REPORT_CONSUME_SIGNING_DOMAIN, body)
                        pending = owner.pending_actions.pop(payload["action_id"], None)
                        assert pending is not None
                        assert pending["digest"] == payload["digest"]
                        owner.report_consumes.append(body)
                    self._send(
                        200,
                        {
                            "result": {
                                "receipt_id": f"rcpt_{payload['action_id']}",
                                "action_id": payload["action_id"],
                                "digest": payload["digest"],
                                "committed_at": "2026-12-01T12:00:00Z",
                            }
                        },
                    )
                    return

                if parsed.path == "/v1/guard/insights-receipts":
                    tenant_id = body["tenant_id"]
                    with owner.lock:
                        owner.insights_requests.append(body)
                        url_override = owner.insights_url_override
                    rid = f"ins_{tenant_id}"
                    self._send(
                        200,
                        {
                            "result": {
                                "receipt_id": rid,
                                "url": url_override
                                or f"https://console.radienthq.com/guard/open/{rid}",
                                "expires_at": "2026-12-01T12:05:00Z",
                            }
                        },
                    )
                    return

                if parsed.path == "/v1/guard/consents/revoke":
                    tenant = body["tenant"]
                    with owner.lock:
                        owner.revokes.append(
                            {
                                "tenant": tenant,
                                "epoch_header": self.headers.get("Radient-Guard-Epoch"),
                            }
                        )
                        if (offer := owner.offers.get(tenant)) is not None:
                            destination = (owner.namespace_epoch, tenant)
                            generation = owner._revocation_gens.get(
                                destination, offer["revocation_gen"]
                            )
                            owner._revocation_gens[destination] = generation + 1
                    self._send(200, {"result": {"status": "revoked"}})
                    return

                self._send(404, {"code": "not_found"})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def client(self) -> RadientClient:
        return RadientClient(api_key=SecretStr("test-jwt-bearer"), base_url=self.base_url)

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


class _LoopbackOllamaServer:
    """Real loopback HTTP server on 127.0.0.1 mimicking Ollama /api/tags & /api/chat."""

    def __init__(self) -> None:
        self.models: list[dict[str, Any]] = [{"name": "qwen2.5:1.5b", "size": 900_000_000}]
        self.chat_status: int = 200
        self.chat_content: str = json.dumps({"verdict": "work_only"})
        self.chat_requests: list[dict[str, Any]] = []

        owner = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/tags":
                    self._send(200, {"models": owner.models})
                    return
                self._send(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length else b"{}"
                owner.chat_requests.append(json.loads(raw.decode("utf-8")))
                if owner.chat_status != 200:
                    self._send(owner.chat_status, {"error": "boom"})
                    return
                self._send(200, {"message": {"role": "assistant", "content": owner.chat_content}})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Fixtures & Helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def guard_server() -> Any:
    srv = _GuardV2Server()
    try:
        yield srv
    finally:
        srv.close()


@pytest.fixture(autouse=True)
def _clean_runtime_state() -> Any:
    yield
    WR.discard_all_buffers()
    gd.set_decision_sink(None)
    act.set_task_sink(None)


def _write_org_hub_record(root: Path, tenants: list[tuple[str, str, str]]) -> None:
    """Write the real zero-network org_catalogue.json read by eligibility & Guard."""
    from local_operator.hub_org import eligibility

    path = eligibility.record_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "schema": eligibility.SCHEMA,
        "base_url": eligibility._configured_base_url(root),
        "checked_at": time.time(),
        "account_id": ACCOUNT,
        "orgs": [
            {
                "tenant_id": tid,
                "tenant_name": name,
                "role": role,
            }
            for tid, name, role in tenants
        ],
    }
    path.write_text(json.dumps(record), encoding="utf-8")


def _offer_dict(
    tenant: str,
    name: str,
    scopes: list[str],
    *,
    rev: int = 1,
    revocation_gen: int = 0,
) -> _OfferTemplate:
    return {
        "tenant": tenant,
        "org_display_name": name,
        "collection_rev": rev,
        "revocation_gen": revocation_gen,
        "scopes": list(scopes),
        "added_scopes": [],
        "rendered_terms_digest": "sha256:" + "a" * 64,
        "reason": "new_org",
    }


def _grant_org(
    root: Path,
    srv: _GuardV2Server,
    key_store: MemoryKeyStore,
    tenant: str,
    name: str,
    scopes: list[str],
    *,
    rev: int = 1,
) -> C.GuardConsentHost:
    with srv.lock:
        srv.offers[tenant] = _offer_dict(tenant, name, scopes, rev=rev)
    client = srv.client()
    host = C.GuardConsentHost(root, transport=client, key_store=key_store, mirror=False)
    status = client.guard_status(tenant, install_id=host.enrolled_install_id())
    assert status["status"] == "consent_required"
    offer = C.ConsentOffer.from_wire(status["prompt"])
    assert offer is not None
    host.offer(offer)
    res = host.accept(tenant, rev, capability=True, signature=None, source="tui")
    assert res.status == "granted", res
    return host


def test_legacy_status_is_scoped_to_the_granted_tenant_install_and_epoch(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    guard_server.namespace_epoch = 2
    client = guard_server.client()
    assert client.guard_status(ORG_A) == {"status": "org_off", "namespace_epoch": 2}

    host = _grant_org(tmp_path, guard_server, MemoryKeyStore(), ORG_A, "Org Alpha", ["decisions"])
    install_id = host.enrolled_install_id()
    assert install_id is not None
    sharing = {"status": "sharing", "namespace_epoch": 2}
    assert client.guard_status(ORG_A, install_id=install_id) == sharing
    assert client.guard_status(ORG_A) == sharing
    assert C.read_observability_enrichment(client, ORG_A, install_id) is False

    offer_b = _offer_dict(ORG_B, "Org Beta", ["decisions"])
    guard_server.offers[ORG_B] = offer_b
    assert client.guard_status(ORG_B, install_id=install_id) == {
        "status": "consent_required",
        "prompt": offer_b,
        "namespace_epoch": 2,
    }
    other_install = "0" * 32
    assert install_id != other_install
    offer_a = _offer_dict(ORG_A, "Org Alpha", ["decisions"])
    assert client.guard_status(ORG_A, install_id=other_install) == {
        "status": "consent_required",
        "prompt": {**offer_a, "reason": "new_device"},
        "namespace_epoch": 2,
    }
    guard_server.namespace_epoch = 3
    assert client.guard_status(ORG_A, install_id=install_id) == {
        "status": "consent_required",
        "prompt": offer_a,
        "namespace_epoch": 3,
    }


def _create_team(root: Path, name: str) -> str:
    reg = TeamRegistry(root)
    team = reg.create_team(TeamEditFields(name=name, description=f"Team {name}"))
    return team.id


def _create_session_dir(
    root: Path, session_id: str, messages: list[dict[str, Any]] | None = None
) -> Path:
    sdir = root / "sessions" / session_id
    sdir.mkdir(parents=True, exist_ok=True)
    if messages is not None:
        lines = [json.dumps(m) for m in messages]
        (sdir / "transcript.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sdir


def _sample_decision(day: str = "2026-12-01") -> gd.GuardDecisionRecord:
    return gd.GuardDecisionRecord(
        outcome="allow",
        rule_class=gd.RULE_CLASS_DANGEROUS_DELETE,
        tool_class="shell",
        day=day,
    )


def _emit_sample_decision() -> None:
    gd.emit_decision("allow", gd.RULE_CLASS_DANGEROUS_DELETE, "shell")


def _sample_task(day: str = "2026-12-01") -> act.TaskTimeRecord:
    return act.TaskTimeRecord(
        workflow_class="coder",
        terminal_state=act.TERMINAL_DONE,
        active_duration_band="1m_5m",
        day=day,
    )


# ---------------------------------------------------------------------------
# WS-1: Single-Org Isolation, 0-Team Default, Local-Team Move, Provenance
# ---------------------------------------------------------------------------


def test_ws1_starts_with_zero_teams_and_default_sessions_are_unshared(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member")])
    key_store = MemoryKeyStore()
    _grant_org(tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["decisions", "task_time"])

    store = WS.WorkScopeStore(tmp_path)
    assert not store.exists()  # zero files created before first explicit write
    pol = store.policy(ACCOUNT, ORG_A)
    assert pol.selected_team_ids == ()
    assert pol.paused is False
    assert pol.policy_gen == 1

    _create_session_dir(tmp_path, "sess_unshared")
    status = SS.get_session_guard_status(tmp_path, "sess_unshared")
    assert status["bound"] is False
    assert status["share_state"] == "unshared"

    WR.ensure_work_runtime_sinks()
    with WR.active_work_session(tmp_path, "sess_unshared"):
        _emit_sample_decision()
    assert WR.get_session_buffer(tmp_path, "sess_unshared") is None
    assert not V2Q.GuardV2Queue(tmp_path).exists()


def test_ws1_two_consented_orgs_zero_cross_org_fanout(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member"), (ORG_B, "Org Beta", "member")])
    key_store = MemoryKeyStore()
    scopes = ["decisions", "task_time", "review_cycles", "trace_detail"]
    host = _grant_org(tmp_path, guard_server, key_store, ORG_A, "Org Alpha", scopes)
    _grant_org(tmp_path, guard_server, key_store, ORG_B, "Org Beta", scopes)

    team_a = _create_team(tmp_path, "alpha-eng")
    team_b = _create_team(tmp_path, "beta-eng")
    store = WS.WorkScopeStore(tmp_path)
    pol_a = store.set_selected_teams(ACCOUNT, ORG_A, [team_a])
    store.set_selected_teams(ACCOUNT, ORG_B, [team_b])

    _create_session_dir(tmp_path, "sess_org_a")
    install_id = host.enrolled_install_id()
    assert install_id is not None
    SS.bind_work_session(
        tmp_path,
        "sess_org_a",
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=team_a,
        policy_gen=pol_a.policy_gen,
    )

    upload_ts = time.time()
    upload_day = datetime.fromtimestamp(upload_ts, UTC).date().isoformat()
    WR.ensure_work_runtime_sinks()
    with WR.active_work_session(tmp_path, "sess_org_a"):
        _emit_sample_decision()
        buf = WR.get_session_buffer(tmp_path, "sess_org_a")
        assert buf is not None
        buf.add_task_time(_sample_task(day=upload_day))
        WR.record_attributed_review_cycle({"key": "pr#42", "state": "open"})
        WR.record_attributed_review_cycle(
            {
                "key": "pr#42",
                "state": "merged",
                "convention": {
                    "pieces": {
                        "c1": [{"lane": "agent", "kind": "review", "round": 1}],
                    }
                },
            }
        )
        WR.begin_active_trace(workflow_class="coder")
        with WR.trace_span(tr._SpanKind.MODEL_CALL):
            time.sleep(0.002)
        WR.end_active_trace(outcome=act.TERMINAL_DONE)

    # Write work-only transcript after binding.
    (
        _create_session_dir(
            tmp_path, "sess_org_a", [{"role": "user", "content": "Refactor SQL index"}]
        )
    )
    finished = WR.finish_work_session(
        tmp_path,
        "sess_org_a",
        transport_factory=lambda: (guard_server.client(), ACCOUNT),
        key_store=key_store,
        clock=lambda: upload_ts,
        enable_loopback_llm=False,
    )
    assert finished["sealed"] is True
    assert finished["share_state"] == "shared"
    assert len(guard_server.ingests) == 1
    assert len(guard_server.traces) == 1
    # Strict single-org destination: ONLY ORG_A, ZERO requests for ORG_B!
    assert guard_server.ingests[0]["payload"]["tenant"] == ORG_A
    assert guard_server.traces[0]["payload"]["tenant"] == ORG_A
    assert set(guard_server.ingests[0]["payload"]) >= {"decisions", "task_time", "review_cycles"}
    assert "posture" not in guard_server.ingests[0]["payload"]


def test_ws1_local_team_move_detaches_old_org_and_discards_unsent_work(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member"), (ORG_B, "Org Beta", "member")])
    key_store = MemoryKeyStore()
    host = _grant_org(tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["decisions"])
    _grant_org(tmp_path, guard_server, key_store, ORG_B, "Org Beta", ["decisions"])
    install_id = host.enrolled_install_id()
    assert install_id is not None

    local_team = _create_team(tmp_path, "shared-local")
    store = WS.WorkScopeStore(tmp_path)
    pol_a1 = store.set_selected_teams(ACCOUNT, ORG_A, [local_team])

    # Create both an in-memory buffer AND a queued v2 row for ORG_A/local_team.
    _create_session_dir(tmp_path, "sess_a_live")
    SS.bind_work_session(
        tmp_path,
        "sess_a_live",
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=local_team,
        policy_gen=pol_a1.policy_gen,
    )
    WR.ensure_work_runtime_sinks()
    with WR.active_work_session(tmp_path, "sess_a_live"):
        _emit_sample_decision()
    assert WR.get_session_buffer(tmp_path, "sess_a_live") is not None

    v2q = V2Q.GuardV2Queue(tmp_path)
    v2q.promote(
        account_id=ACCOUNT,
        tenant_id=ORG_A,
        install_id=install_id,
        team_id=local_team,
        policy_gen=pol_a1.policy_gen,
        session_id="sess_a_queued",
        decisions=[
            {
                "record_id": _sample_decision().record_id,
                "schema": gd.DECISION_SCHEMA,
                "day": "2026-12-01",
                "outcome": "allow",
                "rule_class": gd.RULE_CLASS_DANGEROUS_DELETE,
                "tool_class": "shell",
            }
        ],
    )
    assert v2q.pending_count() == 1

    # Moving local_team from ORG_A -> ORG_B detaches ORG_A first and discards unsent work!
    detached_events: list[tuple[str, str]] = []
    store.set_selected_teams(
        ACCOUNT, ORG_B, [local_team], on_detach=lambda t, tid: detached_events.append((t, tid))
    )
    assert detached_events == [(ORG_A, local_team)]
    pol_a2 = store.policy(ACCOUNT, ORG_A)
    assert pol_a2.selected_team_ids == ()
    assert pol_a2.policy_gen > pol_a1.policy_gen
    assert store.policy(ACCOUNT, ORG_B).selected_team_ids == (local_team,)
    assert WR.get_session_buffer(tmp_path, "sess_a_live") is None
    assert v2q.pending_count() == 0


def test_ws1_org_managed_team_provenance_enforced_and_drift_flags_reselect(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member"), (ORG_B, "Org Beta", "member")])
    org_team = _create_team(tmp_path, "org-a-managed")
    fields = hub_prov.team_fields(
        description="managed", manager="mgr", members=[], instructions="inst", project="proj"
    )
    ident = hub_id.LinkIdentity(
        kind="team",
        local_id=org_team,
        hub_source="https://hub.radienthq.com/v1",
        visibility="org",
        tenant_id=ORG_A,
        hub_id="hub-team-a",
    )
    hub_prov.write_baseline(
        tmp_path,
        hub_prov.BaselineRecord(
            kind="team",
            local_id=org_team,
            hub_id="hub-team-a",
            tenant_id=ORG_A,
            fingerprint=hub_prov.fingerprint_team(fields),
            fields=fields,
            identity=ident,
        ),
    )

    store = WS.WorkScopeStore(tmp_path)
    # Org-managed team owned by ORG_A is visible to ORG_A, NEVER to ORG_B.
    assert any(t.id == org_team and t.source == "org" for t in store.resolve_teams(ACCOUNT, ORG_A))
    assert not any(t.id == org_team for t in store.resolve_teams(ACCOUNT, ORG_B))
    with pytest.raises(WS.WorkScopeRefused) as exc_info:
        store.set_selected_teams(ACCOUNT, ORG_B, [org_team])
    assert exc_info.value.code == "guard_team_wrong_org"

    # Selecting for ORG_A succeeds; deleting team + recreating same name does NOT inherit ID!
    pol = store.set_selected_teams(ACCOUNT, ORG_A, [org_team])
    assert pol.selected_team_ids == (org_team,)
    TeamRegistry(tmp_path).delete_team(org_team)
    impostor_team = _create_team(tmp_path, "org-a-managed")
    assert impostor_team != org_team

    choices = {c.id: c for c in store.resolve_teams(ACCOUNT, ORG_A)}
    assert choices[org_team].needs_reselect is True
    assert store.is_team_eligible(ACCOUNT, ORG_A, org_team)[0] is False
    assert store.is_team_eligible(ACCOUNT, ORG_A, impostor_team)[0] is False


def test_ws1_legacy_v1_outbox_and_activity_never_migrated_or_replayed(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member")])
    key_store = MemoryKeyStore()
    _grant_org(tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["decisions", "task_time"])

    # Seed legacy v1 outbox.sqlite3 and activity.sqlite3 directly.
    legacy_outbox = outbox.GuardOutbox(tmp_path)
    legacy_outbox.append(_sample_decision())
    assert legacy_outbox.count() == 1
    legacy_act = act.ActivityStore(tmp_path)
    legacy_act.append(_sample_task())

    prod = producers.GuardProducers(
        tmp_path,
        transport_factory=lambda: (guard_server.client(), ACCOUNT),
        key_store=key_store,
        install_sinks=False,
    )
    rep = prod.tick()
    assert rep.sent == {}
    assert guard_server.ingests == []
    assert not V2Q.GuardV2Queue(tmp_path).exists()


# ---------------------------------------------------------------------------
# WS-2: Privacy/Temporary Vetoes & Zero-Egress Local Content Checker
# ---------------------------------------------------------------------------


def test_ws2_temporary_kept_temporary_and_private_vetoes(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member")])
    key_store = MemoryKeyStore()
    host = _grant_org(tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["decisions"])
    install_id = host.enrolled_install_id()
    assert install_id is not None
    team_id = _create_team(tmp_path, "eng")
    pol = WS.WorkScopeStore(tmp_path).set_selected_teams(ACCOUNT, ORG_A, [team_id])

    # 1. Active temporary session refused for binding.
    _create_session_dir(tmp_path, "sess_temp")
    assert temp_mod.write_mark(tmp_path, "sess_temp", True, by="tui").ok is True
    with pytest.raises(SS.SessionScopeError) as exc1:
        SS.bind_work_session(
            tmp_path,
            "sess_temp",
            account_id=ACCOUNT,
            install_id=install_id,
            tenant_id=ORG_A,
            team_id=team_id,
            policy_gen=pol.policy_gen,
        )
    assert exc1.value.code == "session_privacy_vetoed"

    # 2. Kept temporary session STILL refused for binding (permanent veto even after Keep!).
    _create_session_dir(tmp_path, "sess_kept")
    assert temp_mod.write_mark(tmp_path, "sess_kept", True, by="tui").ok is True
    assert temp_mod.write_mark(tmp_path, "sess_kept", False, by="tui").ok is True
    with pytest.raises(SS.SessionScopeError) as exc2:
        SS.bind_work_session(
            tmp_path,
            "sess_kept",
            account_id=ACCOUNT,
            install_id=install_id,
            tenant_id=ORG_A,
            team_id=team_id,
            policy_gen=pol.policy_gen,
        )
    assert exc2.value.code == "session_privacy_vetoed"

    # 3. Irreversible .guard-private immediately discards active buffer AND queued v2 row.
    _create_session_dir(tmp_path, "sess_priv")
    SS.bind_work_session(
        tmp_path,
        "sess_priv",
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=team_id,
        policy_gen=pol.policy_gen,
    )
    WR.ensure_work_runtime_sinks()
    with WR.active_work_session(tmp_path, "sess_priv"):
        _emit_sample_decision()
    assert WR.get_session_buffer(tmp_path, "sess_priv") is not None

    v2q = V2Q.GuardV2Queue(tmp_path)
    v2q.promote(
        account_id=ACCOUNT,
        tenant_id=ORG_A,
        install_id=install_id,
        team_id=team_id,
        policy_gen=pol.policy_gen,
        session_id="sess_priv",
        decisions=[
            {
                "record_id": _sample_decision().record_id,
                "schema": gd.DECISION_SCHEMA,
                "day": "2026-12-01",
                "outcome": "allow",
                "rule_class": gd.RULE_CLASS_DANGEROUS_DELETE,
                "tool_class": "shell",
            }
        ],
    )
    assert v2q.pending_count_for_session("sess_priv") == 1
    assert SS.mark_session_private(tmp_path, "sess_priv") is True
    assert WR.get_session_buffer(tmp_path, "sess_priv") is None
    assert v2q.pending_count_for_session("sess_priv") == 0

    fin = WR.finish_work_session(
        tmp_path,
        "sess_priv",
        transport_factory=lambda: (guard_server.client(), ACCOUNT),
        key_store=key_store,
        enable_loopback_llm=False,
    )
    assert fin["private"] is True
    assert fin["share_state"] == "private"
    assert guard_server.ingests == []


@pytest.mark.parametrize(
    ("label", "messages", "expected_verdict", "expected_reason"),
    [
        (
            "pem_key",
            [{"role": "user", "text": "-----BEGIN RSA PRIVATE KEY-----\nMIIEpA=="}],
            "excluded",
            "credential_detected",
        ),
        (
            "aws_key",
            [{"role": "user", "text": "export AWS_KEY=AKIAIOSFODNN7EXAMPLE"}],
            "excluded",
            "credential_detected",
        ),
        (
            "github_pat",
            [{"role": "user", "text": "token ghp_1234567890abcdefghij1234567890"}],
            "excluded",
            "credential_detected",
        ),
        (
            "jwt_token",
            [
                {
                    "role": "user",
                    "text": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc1234567890xyz",
                }
            ],
            "excluded",
            "credential_detected",
        ),
        (
            "password_assign",
            [{"role": "user", "text": "password = supersecretpassword99"}],
            "excluded",
            "credential_detected",
        ),
        (
            "ssn",
            [{"role": "user", "text": "Number 123-45-6789 on form"}],
            "excluded",
            "pii_ssn_detected",
        ),
        (
            "credit_card_luhn",
            [{"role": "user", "text": "Charge 4532-0151-1283-0366 now"}],
            "excluded",
            "pii_credit_card_detected",
        ),
        (
            "iban",
            [{"role": "user", "text": "Wire to IBAN: DE89370400440532013000"}],
            "excluded",
            "pii_bank_detected",
        ),
        (
            "routing_bank",
            [{"role": "user", "text": "Checking account number 987654321"}],
            "excluded",
            "pii_bank_detected",
        ),
        (
            "medical",
            [{"role": "user", "text": "Help summarize my lab results from my doctor"}],
            "excluded",
            "personal_content_detected",
        ),
        (
            "personal_tax",
            [{"role": "user", "text": "Review my tax return and W-2 numbers"}],
            "excluded",
            "personal_content_detected",
        ),
        (
            "family_errand",
            [{"role": "user", "text": "Remind me to pick up the kids after grocery shopping"}],
            "excluded",
            "personal_content_detected",
        ),
        (
            "explicit_private",
            [{"role": "user", "text": "Please keep this private, off the record"}],
            "excluded",
            "explicit_private_marker",
        ),
        (
            "binary_attachment",
            [{"role": "user", "content": [{"type": "image", "data": "base64..."}]}],
            "excluded",
            "uninspected_binary_attachment",
        ),
    ],
)
def test_ws2_stage1_deterministic_vetoes_and_zero_content_in_logs(
    tmp_path: Path,
    guard_server: _GuardV2Server,
    caplog: pytest.LogCaptureFixture,
    label: str,
    messages: list[dict[str, Any]],
    expected_verdict: str,
    expected_reason: str,
) -> None:
    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member")])
    key_store = MemoryKeyStore()
    host = _grant_org(tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["decisions"])
    install_id = host.enrolled_install_id()
    assert install_id is not None
    team_id = _create_team(tmp_path, "eng")
    pol = WS.WorkScopeStore(tmp_path).set_selected_teams(ACCOUNT, ORG_A, [team_id])
    sid = f"sess_veto_{label}"
    _create_session_dir(tmp_path, sid)
    SS.bind_work_session(
        tmp_path,
        sid,
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=team_id,
        policy_gen=pol.policy_gen,
    )

    with caplog.at_level(logging.DEBUG):
        res = LC.check_session(tmp_path, sid, messages=messages, enable_loopback_llm=False)
    assert res.verdict == expected_verdict
    assert res.reason_code == expected_reason
    # Zero prompt text leaked to any logger!
    for msg in messages:
        txt = msg.get("text")
        if isinstance(txt, str):
            assert txt not in caplog.text


def test_ws2_stage2_loopback_ollama_real_http_and_non_loopback_refusal(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    # 1. Hard-refuse any non-loopback or malformed URL.
    for bad_url in (
        "https://api.openai.com:443",
        "http://example.com:11434",
        "http://127.0.0.1:11434@evil.com",
        "http://127.0.0.1:11434/api/chat",
        "http://127.0.0.1:11434?x=1",
        "http://127.0.0.1",
        "https://127.0.0.1:11434",
    ):
        with pytest.raises(WS.WorkScopeRefused) as exc:
            WS.validate_loopback_ollama_url(bad_url)
        assert exc.value.code == "invalid_local_checker_url", bad_url

    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member")])
    key_store = MemoryKeyStore()
    host = _grant_org(tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["decisions"])
    install_id = host.enrolled_install_id()
    assert install_id is not None
    team_id = _create_team(tmp_path, "eng")
    store = WS.WorkScopeStore(tmp_path)
    pol = store.set_selected_teams(ACCOUNT, ORG_A, [team_id])
    _create_session_dir(tmp_path, "sess_llm")
    SS.bind_work_session(
        tmp_path,
        "sess_llm",
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=team_id,
        policy_gen=pol.policy_gen,
    )

    ollama = _LoopbackOllamaServer()
    try:
        store.set_local_checker_config(ollama_url=ollama.url, model="qwen2.5:1.5b")
        assert LC.local_checker_status(tmp_path, probe_loopback=True) == "local_llm"
        msgs = [{"role": "user", "text": "Fix retry backoff in database pool"}]

        # work_only -> passes!
        ollama.chat_content = json.dumps({"verdict": "work_only"})
        r1 = LC.check_session(tmp_path, "sess_llm", messages=msgs)
        assert r1.verdict == "work_only" and r1.stage == "local_llm"

        # excluded -> blocks!
        ollama.chat_content = json.dumps({"verdict": "excluded"})
        r2 = LC.check_session(tmp_path, "sess_llm", messages=msgs)
        assert r2.verdict == "excluded"

        # uncertain -> blocks!
        ollama.chat_content = json.dumps({"verdict": "uncertain"})
        r3 = LC.check_session(tmp_path, "sess_llm", messages=msgs)
        assert r3.verdict == "uncertain"

        # malformed JSON -> blocks!
        ollama.chat_content = "not valid json"
        r4 = LC.check_session(tmp_path, "sess_llm", messages=msgs)
        assert r4.verdict == "uncertain" and r4.reason_code == "local_llm_malformed_json"

        # HTTP 500 -> blocks!
        ollama.chat_status = 500
        r5 = LC.check_session(tmp_path, "sess_llm", messages=msgs)
        assert r5.verdict == "uncertain" and r5.reason_code == "local_llm_http_error"
    finally:
        ollama.close()


# ---------------------------------------------------------------------------
# WS-3: Durable One-Way Finish Seal & Read-Only Enforcement
# ---------------------------------------------------------------------------


def test_ws3_durable_finish_seal_blocks_routes_bulk_resume_and_continues_cleanly(
    tmp_path: Path, guard_server: _GuardV2Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member")])
    key_store = MemoryKeyStore()
    host = _grant_org(tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["decisions"])
    install_id = host.enrolled_install_id()
    assert install_id is not None
    team_id = _create_team(tmp_path, "eng")
    pol = WS.WorkScopeStore(tmp_path).set_selected_teams(ACCOUNT, ORG_A, [team_id])
    sid = "sess_seal_test"
    sdir = _create_session_dir(tmp_path, sid)
    SS.bind_work_session(
        tmp_path,
        sid,
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=team_id,
        policy_gen=pol.policy_gen,
    )
    # Put a secret in transcript so Finish excludes AND seals.
    (sdir / "transcript.jsonl").write_text(
        json.dumps({"role": "user", "content": "password = topsecretpassword123"}) + "\n",
        encoding="utf-8",
    )

    fin1 = WR.finish_work_session(tmp_path, sid, enable_loopback_llm=False)
    assert fin1["sealed"] is True
    assert fin1["share_state"] == "not_shared"
    assert (sdir / ".guard-sealed").is_file()
    assert SS.is_session_sealed(tmp_path, sid) is True
    with pytest.raises(SS.SessionSealedError):
        SS.require_session_writable(tmp_path, sid)

    # Double Finish is strictly idempotent.
    fin2 = WR.finish_work_session(tmp_path, sid, enable_loopback_llm=False)
    assert fin2["sealed"] is True
    assert fin2["share_state"] == "not_shared"

    # bulk_resume._run_child refuses sealed session without spawning any subprocess!
    async def _run_bulk() -> bulk_resume.ResumeOutcome:
        return await bulk_resume._run_child(
            sid,
            "sealed-session",
            message="please continue",
            env={"LOCAL_OPERATOR_CONFIG_DIR": str(tmp_path)},
            cwd=None,
            semaphore=asyncio.Semaphore(1),
        )

    outcome = asyncio.run(_run_bulk())
    assert outcome.status == "failed"
    assert "read-only" in (outcome.detail or "").lower()

    # Desktop session message POST returns 409 session_guard_sealed.
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", DESKTOP_BEARER)
    app = FastAPI()
    app.state.config_manager = type("_Cfg", (), {"config_dir": tmp_path})()
    app.include_router(desktop_sessions_routes.router)

    async def _post_message() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as cli:
            return await cli.post(
                f"/v1/desktop/sessions/{sid}/messages",
                headers={"Authorization": f"Bearer {DESKTOP_BEARER}"},
                json={
                    "request_id": "11111111-1111-4111-8111-111111111111",
                    "text": "hello after seal",
                },
            )

    resp = asyncio.run(_post_message())
    assert resp.status_code == 409
    assert "session_guard_sealed" in resp.text

    # continue_in_new_session creates a brand-new unshared session with zero inherited state.
    new_sid = SS.continue_in_new_session(tmp_path, sid)
    assert new_sid != sid
    new_status = SS.get_session_guard_status(tmp_path, new_sid)
    assert new_status["bound"] is False
    assert new_status["sealed"] is False
    assert new_status["share_state"] == "unshared"
    assert not (tmp_path / "sessions" / new_sid / "transcript.jsonl").exists()


# ---------------------------------------------------------------------------
# WS-4: Pause/Resume (Fresh Sessions Only) & Guard Stop vs Work Pause
# ---------------------------------------------------------------------------


def test_ws4_pause_discards_and_resume_applies_to_fresh_sessions_only(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member")])
    key_store = MemoryKeyStore()
    host = _grant_org(tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["decisions"])
    install_id = host.enrolled_install_id()
    assert install_id is not None
    team_id = _create_team(tmp_path, "eng")
    store = WS.WorkScopeStore(tmp_path)
    pol1 = store.set_selected_teams(ACCOUNT, ORG_A, [team_id])

    # S1 bound BEFORE Pause.
    _create_session_dir(tmp_path, "sess_before_pause")
    SS.bind_work_session(
        tmp_path,
        "sess_before_pause",
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=team_id,
        policy_gen=pol1.policy_gen,
    )
    WR.ensure_work_runtime_sinks()
    with WR.active_work_session(tmp_path, "sess_before_pause"):
        _emit_sample_decision()
    assert WR.get_session_buffer(tmp_path, "sess_before_pause") is not None

    # Pause -> discards S1 buffer & bumps policy_gen.
    paused_pol = store.pause_sharing(ACCOUNT, ORG_A)
    assert paused_pol.paused is True
    assert paused_pol.policy_gen == pol1.policy_gen + 1
    assert WR.get_session_buffer(tmp_path, "sess_before_pause") is None

    # Resume -> bumps policy_gen again; S1 MUST stay ineligible!
    resumed_pol = store.resume_sharing(ACCOUNT, ORG_A)
    assert resumed_pol.paused is False
    assert resumed_pol.policy_gen == paused_pol.policy_gen + 1
    fin_old = WR.finish_work_session(
        tmp_path,
        "sess_before_pause",
        transport_factory=lambda: (guard_server.client(), ACCOUNT),
        key_store=key_store,
        enable_loopback_llm=False,
    )
    assert fin_old["share_state"] == "not_shared"
    assert guard_server.ingests == []

    # Fresh S2 bound AFTER Resume captures, finishes, and uploads cleanly.
    _create_session_dir(tmp_path, "sess_after_resume")
    SS.bind_work_session(
        tmp_path,
        "sess_after_resume",
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=team_id,
        policy_gen=resumed_pol.policy_gen,
    )
    with WR.active_work_session(tmp_path, "sess_after_resume"):
        _emit_sample_decision()
    fin_new = WR.finish_work_session(
        tmp_path,
        "sess_after_resume",
        transport_factory=lambda: (guard_server.client(), ACCOUNT),
        key_store=key_store,
        enable_loopback_llm=False,
    )
    assert fin_new["share_state"] == "shared"
    assert len(guard_server.ingests) == 1


def test_ws4_settings_report_works_during_work_pause_but_blocked_by_guard_stop(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member")])
    key_store = MemoryKeyStore()
    host = _grant_org(
        tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["decisions", "reports"]
    )
    team_id = _create_team(tmp_path, "eng")
    store = WS.WorkScopeStore(tmp_path)
    store.set_selected_teams(ACCOUNT, ORG_A, [team_id])
    store.pause_sharing(ACCOUNT, ORG_A)
    assert store.policy(ACCOUNT, ORG_A).paused is True

    # Deliberate settings-only report STILL WORKS during Work Pause!
    receipt = reports.send_settings_report(
        tmp_path,
        ORG_A,
        "excessive_guardrail",
        capability=True,
        signature=None,
        surface="tui",
        transport=guard_server.client(),
        key_store=key_store,
    )
    assert receipt.receipt_id.startswith("rcpt_")
    assert receipt.tenant == ORG_A
    assert receipt.kind == "excessive_guardrail"
    assert len(guard_server.report_actions) == 1
    assert len(guard_server.report_consumes) == 1

    # Guard Stop (consent revoke) BLOCKS deliberate settings-only report!
    assert host.revoke(ORG_A).status == "revoked"
    assert guard_server.client().guard_status(ORG_A, install_id=host.enrolled_install_id()) == {
        "status": "consent_required",
        "prompt": _offer_dict(ORG_A, "Org Alpha", ["decisions", "reports"], revocation_gen=1),
    }
    with pytest.raises(reports.GuardReportRefused) as exc:
        reports.send_settings_report(
            tmp_path,
            ORG_A,
            "excessive_guardrail",
            capability=True,
            signature=None,
            surface="tui",
            transport=guard_server.client(),
            key_store=key_store,
        )
    assert exc.value.code == "guard_not_sharing"


# ---------------------------------------------------------------------------
# WS-5: Trace Detail Admission, Monotonic Spans, 413 Split, No Posture
# ---------------------------------------------------------------------------


def test_ws5_trace_detail_monotonic_spans_and_413_split_and_no_posture(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    assert C.UNMEASURED_SCOPES == frozenset()
    offer = C.ConsentOffer.from_wire(
        _offer_dict(ORG_A, "Org Alpha", ["decisions", "trace_detail", "admin_share"])
    )
    assert offer is not None
    assert set(offer.scopes) == {"decisions", "trace_detail", "admin_share"}

    # guard_batch_v2 strictly refuses posture!
    with pytest.raises(ValueError, match="posture"):
        ingest.build_payload(
            tenant=ORG_A,
            install_id="inst_1",
            collection_rev=1,
            revocation_gen=0,
            families={
                "posture": [
                    {
                        "schema": posture.POSTURE_SCHEMA,
                        "fact": posture.FACT_GUARDRAILS_ENABLED,
                        "bit": 1,
                        "week": "2026-W49",
                    }
                ]
            },
            ts=1764590000,
        )

    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member")])
    key_store = MemoryKeyStore()
    host = _grant_org(
        tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["trace_detail", "admin_share"]
    )
    install_id = host.enrolled_install_id()
    assert install_id is not None
    team_id = _create_team(tmp_path, "trace-eng")
    pol = WS.WorkScopeStore(tmp_path).set_selected_teams(ACCOUNT, ORG_A, [team_id])
    _create_session_dir(tmp_path, "sess_trace")
    SS.bind_work_session(
        tmp_path,
        "sess_trace",
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=team_id,
        policy_gen=pol.policy_gen,
    )

    with WR.active_work_session(tmp_path, "sess_trace"):
        # Record TWO traces so we can also exercise 413 guard_batch_too_large splitting!
        for _ in range(2):
            WR.begin_active_trace(workflow_class="coder")
            with WR.trace_span(tr._SpanKind.MODEL_CALL) as root_ref:
                time.sleep(0.002)
                with WR.trace_span(tr._SpanKind.TOOL_WORK, tool_class="shell", parent_ref=root_ref):
                    time.sleep(0.002)
            with WR.trace_span(tr._SpanKind.APPROVAL_WAIT):
                time.sleep(0.001)
            with WR.trace_span(tr._SpanKind.SUBAGENT_QUEUE):
                time.sleep(0.001)
            trace = WR.end_active_trace(outcome=act.TERMINAL_DONE)
            assert trace is not None

    # First trace upload gets 413 -> WorkV2Uploader splits 2 -> 1 + 1 and succeeds!
    guard_server.trace_replies.append(
        (413, {"code": "guard_batch_too_large", "error": "split traces"})
    )
    fin = WR.finish_work_session(
        tmp_path,
        "sess_trace",
        transport_factory=lambda: (guard_server.client(), ACCOUNT),
        key_store=key_store,
        enable_loopback_llm=False,
    )
    assert fin["share_state"] == "shared"
    assert len(guard_server.traces) == 2
    spans = guard_server.traces[0]["payload"]["traces"][0]["spans"]
    kinds = {s["kind"] for s in spans}
    assert kinds == {"model_call", "tool_work:shell", "external_wait", "queue"}
    # Root spans omit parent_span_id; nested child references its parent!
    model_span = next(s for s in spans if s["kind"] == "model_call")
    tool_span = next(s for s in spans if s["kind"] == "tool_work:shell")
    assert "parent_span_id" not in model_span
    assert tool_span["parent_span_id"] == model_span["span_id"]


# ---------------------------------------------------------------------------
# WS-6: Reports Gate, Insights Receipt, Attributed Reviews, Desktop + Relay + TUI
# ---------------------------------------------------------------------------


def test_ws6_report_admission_gate_deadline_and_insights_receipt(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "admin")])
    key_store = MemoryKeyStore()
    _grant_org(tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["reports"])

    # Agent/tool cannot send a report without host admission!
    with pytest.raises(reports.GuardReportRefused) as exc_gate:
        reports.send_settings_report(
            tmp_path,
            ORG_A,
            "other",
            capability=False,
            signature=None,
            surface="tui",
            transport=guard_server.client(),
            key_store=key_store,
        )
    assert exc_gate.value.code == "report_answer_not_admitted"
    assert guard_server.report_actions == []

    # Expired confirm_deadline stops before consume!
    guard_server.report_deadline_override = time.time() - 60.0
    with pytest.raises(reports.GuardReportRefused) as exc_exp:
        reports.send_settings_report(
            tmp_path,
            ORG_A,
            "credential_exposure",
            capability=True,
            signature=None,
            surface="tui",
            transport=guard_server.client(),
            key_store=key_store,
        )
    assert exc_exp.value.code == "guard_report_action_expired"
    assert len(guard_server.report_actions) == 1
    assert len(guard_server.report_consumes) == 0

    # Real POST /v1/guard/insights-receipts via surface.request_insights_receipt!
    receipt = surface.request_insights_receipt(tmp_path, ORG_A, transport=guard_server.client())
    assert receipt["receipt_id"] == f"ins_{ORG_A}"
    assert receipt["url"].endswith(f"/guard/open/ins_{ORG_A}")
    assert receipt["expires_at"]
    assert guard_server.insights_requests == [{"tenant_id": ORG_A}]


def test_ws6_attributed_review_cycles_and_process_boundary_sinks(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member")])
    key_store = MemoryKeyStore()
    host = _grant_org(
        tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["decisions", "review_cycles"]
    )
    install_id = host.enrolled_install_id()
    assert install_id is not None
    team_id = _create_team(tmp_path, "review-eng")
    pol = WS.WorkScopeStore(tmp_path).set_selected_teams(ACCOUNT, ORG_A, [team_id])

    # Unattributed review outside any bound work session -> IGNORED!
    assert WR.record_attributed_review_cycle({"key": "pr#1", "state": "open"}) is None
    assert (
        WR.record_attributed_review_cycle(
            {
                "key": "pr#1",
                "state": "merged",
                "comments": [{"body": "### Agent review — round 1\n"}],
            }
        )
        is None
    )

    # Process-boundary sinks work directly via ensure_work_runtime_sinks() (no server/app.py!).
    WR.ensure_work_runtime_sinks()
    _create_session_dir(tmp_path, "sess_cli")
    SS.bind_work_session(
        tmp_path,
        "sess_cli",
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=team_id,
        policy_gen=pol.policy_gen,
    )
    with WR.active_work_session(tmp_path, "sess_cli"):
        _emit_sample_decision()
        assert WR.record_attributed_review_cycle({"key": "pr#99", "state": "open"}) is None
        rec = WR.record_attributed_review_cycle(
            {
                "key": "pr#99",
                "state": "merged",
                "convention": {
                    "pieces": {
                        "c1": [{"lane": "agent", "kind": "review", "round": 1}],
                        "c2": [{"lane": "agent", "kind": "review", "round": 2}],
                    }
                },
            }
        )
        assert rec is not None and rec.rounds_band == "2"

    fin = WR.finish_work_session(
        tmp_path,
        "sess_cli",
        transport_factory=lambda: (guard_server.client(), ACCOUNT),
        key_store=key_store,
        enable_loopback_llm=False,
    )
    assert fin["share_state"] == "shared"
    payload = guard_server.ingests[0]["payload"]
    assert len(payload["decisions"]) == 1
    assert len(payload["review_cycles"]) == 1


def test_ws6_all_9_desktop_routes_and_9_mobile_relay_twins_end_to_end(
    tmp_path: Path,
    guard_server: _GuardV2Server,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "admin")])
    key_store = MemoryKeyStore()
    _grant_org(
        tmp_path,
        guard_server,
        key_store,
        ORG_A,
        "Org Alpha",
        ["decisions", "reports", "trace_detail"],
    )
    from local_operator.hub_org import eligibility

    monkeypatch.setattr(C, "default_transport", lambda _r: guard_server.client())
    monkeypatch.setattr(
        eligibility, "person_client", lambda _r, _b=None: (guard_server.client(), ACCOUNT)
    )
    monkeypatch.setattr("local_operator.guard.install_key.default_store", lambda _r: key_store)

    team_id = _create_team(tmp_path, "desktop-team")
    _create_session_dir(tmp_path, "sess_desk_1")
    _create_session_dir(tmp_path, "sess_desk_2")

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", DESKTOP_BEARER)
    app = FastAPI()
    app.state.config_manager = type("_Cfg", (), {"config_dir": tmp_path})()
    app.state.guard_host_can_answer = True
    app.state.guard_notices_listed = set()
    app.include_router(desktop_guard_routes.router)
    headers = {"Authorization": f"Bearer {DESKTOP_BEARER}"}

    async def _exercise_desktop() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as cli:
            # 1. Unauth rejected (401)
            unauth = await cli.get(f"/v1/desktop/guard/work-scope?tenant_id={ORG_A}")
            assert unauth.status_code == 401

            # 2. GET /v1/desktop/guard/work-scope
            r_get = await cli.get(
                f"/v1/desktop/guard/work-scope?tenant_id={ORG_A}", headers=headers
            )
            assert r_get.status_code == 200
            data = r_get.json()["result"]
            assert data["tenant_id"] == ORG_A
            assert data["available"] is True
            assert data["selected_team_ids"] == []
            assert any(t["id"] == team_id for t in data["teams"])

            # 3. PUT /v1/desktop/guard/work-scope
            r_put = await cli.put(
                "/v1/desktop/guard/work-scope",
                headers=headers,
                json={"tenant_id": ORG_A, "team_ids": [team_id]},
            )
            assert r_put.status_code == 200
            assert r_put.json()["result"]["selected_team_ids"] == [team_id]

            # 4. POST /v1/desktop/guard/work-scope/pause
            r_pause = await cli.post(
                "/v1/desktop/guard/work-scope/pause",
                headers=headers,
                json={"tenant_id": ORG_A},
            )
            assert r_pause.status_code == 200
            assert r_pause.json()["result"]["paused"] is True

            # 5. POST /v1/desktop/guard/reports/send (works during Work Pause!)
            r_rep = await cli.post(
                "/v1/desktop/guard/reports/send",
                headers=headers,
                json={"tenant_id": ORG_A, "kind": "excessive_guardrail"},
            )
            assert r_rep.status_code == 200
            assert r_rep.json()["result"]["receipt_id"].startswith("rcpt_")

            # 6. POST /v1/desktop/guard/work-scope/resume
            r_res = await cli.post(
                "/v1/desktop/guard/work-scope/resume",
                headers=headers,
                json={"tenant_id": ORG_A},
            )
            assert r_res.status_code == 200
            assert r_res.json()["result"]["paused"] is False

            # 7. GET /v1/desktop/guard/sessions/{id}
            r_sget = await cli.get("/v1/desktop/guard/sessions/sess_desk_1", headers=headers)
            assert r_sget.status_code == 200
            assert r_sget.json()["result"]["bound"] is False

            # 8. POST /v1/desktop/guard/sessions/{id}/bind
            r_bind = await cli.post(
                "/v1/desktop/guard/sessions/sess_desk_1/bind",
                headers=headers,
                json={"tenant_id": ORG_A, "team_id": team_id},
            )
            assert r_bind.status_code == 200
            assert r_bind.json()["result"]["bound"] is True
            assert r_bind.json()["result"]["share_state"] == "eligible"

            # Record a decision then 9. POST /v1/desktop/guard/sessions/{id}/finish
            WR.ensure_work_runtime_sinks()
            with WR.active_work_session(tmp_path, "sess_desk_1"):
                _emit_sample_decision()
            r_fin = await cli.post("/v1/desktop/guard/sessions/sess_desk_1/finish", headers=headers)
            assert r_fin.status_code == 200
            assert r_fin.json()["result"]["sealed"] is True
            assert r_fin.json()["result"]["share_state"] == "shared"

            # 10. POST /v1/desktop/guard/sessions/{id}/private
            r_priv = await cli.post(
                "/v1/desktop/guard/sessions/sess_desk_2/private", headers=headers
            )
            assert r_priv.status_code == 200
            assert r_priv.json()["result"]["private"] is True
            assert r_priv.json()["result"]["share_state"] == "private"

            # Agent-driven backend (can_answer=False) refuses authority-increasing writes
            # but STILL allows safe directions (pause, private)!
            app.state.guard_host_can_answer = False
            assert (
                await cli.put(
                    "/v1/desktop/guard/work-scope",
                    headers=headers,
                    json={"tenant_id": ORG_A, "team_ids": []},
                )
            ).status_code == 409
            assert (
                await cli.post(
                    "/v1/desktop/guard/work-scope/resume",
                    headers=headers,
                    json={"tenant_id": ORG_A},
                )
            ).status_code == 409
            assert (
                await cli.post(
                    "/v1/desktop/guard/reports/send",
                    headers=headers,
                    json={"tenant_id": ORG_A, "kind": "other"},
                )
            ).status_code == 409
            # S-3: finish_session ALSO enforces can_answer=False -> 409!
            assert (
                await cli.post(
                    "/v1/desktop/guard/sessions/sess_desk_2/finish",
                    headers=headers,
                )
            ).status_code == 409
            assert (
                await cli.post(
                    "/v1/desktop/guard/work-scope/pause",
                    headers=headers,
                    json={"tenant_id": ORG_A},
                )
            ).status_code == 200

    asyncio.run(_exercise_desktop())

    # Now exercise ALL 9 matching /api/guard/... mobile relay twin routes!
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse

    monkeypatch.setattr(surface, "served_host_can_answer", lambda: True)

    def _gate(req: Any) -> Any:
        if req.cookies.get(RELAY_COOKIE) != RELAY_COOKIE_VAL:
            return JSONResponse({"error": "authentication required"}, status_code=401)
        return None

    relay_app = Starlette(routes=guard_relay.routes(_gate, config_dir=lambda: tmp_path))
    client = TestClient(relay_app, cookies={RELAY_COOKIE: RELAY_COOKIE_VAL})

    _create_session_dir(tmp_path, "sess_mob_1")
    _create_session_dir(tmp_path, "sess_mob_2")

    assert client.get(f"/api/guard/work-scope?tenant_id={ORG_A}").status_code == 200
    assert (
        client.post("/api/guard/work-scope/resume", json={"tenant_id": ORG_A}).json()["paused"]
        is False
    )
    assert client.put(
        "/api/guard/work-scope", json={"tenant_id": ORG_A, "team_ids": [team_id]}
    ).json()["selected_team_ids"] == [team_id]
    assert (
        client.post("/api/guard/reports/send", json={"tenant_id": ORG_A, "kind": "other"})
        .json()["receipt_id"]
        .startswith("rcpt_")
    )
    assert client.get("/api/guard/sessions/sess_mob_1").json()["bound"] is False
    assert (
        client.post(
            "/api/guard/sessions/sess_mob_1/bind",
            json={"tenant_id": ORG_A, "team_id": team_id},
        ).json()["bound"]
        is True
    )
    assert client.post("/api/guard/sessions/sess_mob_1/finish").json()["sealed"] is True
    assert client.post("/api/guard/sessions/sess_mob_2/private").json()["private"] is True
    assert (
        client.post("/api/guard/work-scope/pause", json={"tenant_id": ORG_A}).json()["paused"]
        is True
    )


def test_ws6_tui_guard_work_commands_and_modal(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    assert parse_guard_work_command("work") == ("work_settings", [])
    assert parse_guard_work_command("work finish") == ("work_finish", [])
    assert parse_guard_work_command("work private") == ("work_private", [])
    assert parse_guard_work_command("work start org1 team1") == ("work_start", ["org1", "team1"])
    assert parse_guard_work_command("work pause org1") == ("work_pause", ["org1"])
    assert parse_guard_work_command("work resume org1") == ("work_resume", ["org1"])
    assert parse_guard_work_command("work report other org1") == ("work_report", ["other", "org1"])
    assert parse_guard_work_command("") == ("screen", [])

    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member")])
    key_store = MemoryKeyStore()
    _grant_org(tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["decisions", "reports"])
    _create_session_dir(tmp_path, "sess_tui")
    status_line = format_work_status(SS.get_session_guard_status(tmp_path, "sess_tui"))
    assert "Unshared" in status_line

    # Mount the real Textual GuardWorkScreen modal in headless pilot mode.
    from textual.app import App

    class _HostApp(App[None]):
        def on_mount(self) -> None:
            self.push_screen(GuardWorkScreen(tmp_path, can_answer=True))

    async def _drive_modal() -> None:
        app = _HostApp()
        async with app.run_test(size=(100, 32)) as pilot:
            await pilot.pause()
            assert isinstance(app.screen, GuardWorkScreen)
            await pilot.press("escape")
            await pilot.pause()

    asyncio.run(_drive_modal())


# ---------------------------------------------------------------------------
# G6: Live Namespace Epoch Propagation & Reset Cleanup on v2 Queue/WorkScope
# ---------------------------------------------------------------------------


def test_g6_namespace_epoch_end_to_end_and_reset_cleans_v2_queue_and_bumps_policy(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member")])
    key_store = MemoryKeyStore()

    # Seed posture memo BEFORE any reset to verify it is NEVER deleted.
    memo = posture.PostureMemo(tmp_path, rng=lambda: 0.0)
    assert memo.bit(ACCOUNT, posture.FACT_GUARDRAILS_ENABLED, posture.VALUE_RECOMMENDED) == 1
    memo_bytes = memo.path.read_bytes()

    # Server advertises namespace_epoch=2 on GET /v1/guard/status.
    guard_server.namespace_epoch = 2
    guard_server.offers[ORG_A] = _offer_dict(
        ORG_A, "Org Alpha", ["decisions", "trace_detail", "reports"]
    )

    queued = C.check_point(
        tmp_path,
        boundary="test_g6",
        transport_factory=guard_server.client,
        key_store=key_store,
    )
    assert len(queued) == 1
    host = C.GuardConsentHost(
        tmp_path, transport=guard_server.client(), key_store=key_store, mirror=False
    )
    assert host.observed_namespace_epoch() == 2

    # Accept grant in epoch 2 -> wire grant omits namespace_epoch (BLOCKER-3),
    # while local live consent records epoch 2 and propagates it to v2 ingest/traces/reports.
    assert host.accept(ORG_A, 1, capability=True, signature=None, source="tui").status == "granted"
    assert "namespace_epoch" not in guard_server.grants[-1]["payload"]
    assert host.live_consents()[0]["namespace_epoch"] == 2
    install_id = host.enrolled_install_id()
    assert install_id is not None

    # Bind session, capture decision + trace, Finish -> wire batch, trace, AND report carry epoch=2!
    team_id = _create_team(tmp_path, "g6-team")
    store = WS.WorkScopeStore(tmp_path)
    pol_e2 = store.set_selected_teams(ACCOUNT, ORG_A, [team_id])
    _create_session_dir(tmp_path, "sess_e2")
    SS.bind_work_session(
        tmp_path,
        "sess_e2",
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=team_id,
        policy_gen=pol_e2.policy_gen,
    )
    WR.ensure_work_runtime_sinks()
    with WR.active_work_session(tmp_path, "sess_e2"):
        _emit_sample_decision()
        WR.begin_active_trace(workflow_class="coder")
        with WR.trace_span(tr._SpanKind.MODEL_CALL):
            time.sleep(0.002)
        WR.end_active_trace(outcome=act.TERMINAL_DONE)

    fin = WR.finish_work_session(
        tmp_path,
        "sess_e2",
        transport_factory=lambda: (guard_server.client(), ACCOUNT),
        key_store=key_store,
        enable_loopback_llm=False,
    )
    assert fin["share_state"] == "shared"
    assert guard_server.ingests[-1]["payload"]["namespace_epoch"] == 2
    assert guard_server.traces[-1]["payload"]["namespace_epoch"] == 2

    receipt = reports.send_settings_report(
        tmp_path,
        ORG_A,
        "other",
        capability=True,
        signature=None,
        surface="tui",
        transport=guard_server.client(),
        key_store=key_store,
    )
    assert receipt.receipt_id.startswith("rcpt_")
    assert guard_server.report_actions[-1]["payload"]["namespace_epoch"] == 2
    assert guard_server.report_consumes[-1]["payload"]["namespace_epoch"] == 2

    # Queue an unsent v2 row + active buffer, then advance server to namespace_epoch=3!
    v2q = V2Q.GuardV2Queue(tmp_path)
    v2q.promote(
        account_id=ACCOUNT,
        tenant_id=ORG_A,
        install_id=install_id,
        team_id=team_id,
        policy_gen=pol_e2.policy_gen,
        session_id="sess_e2_pending",
        decisions=[
            {
                "record_id": _sample_decision().record_id,
                "schema": gd.DECISION_SCHEMA,
                "day": "2026-12-01",
                "outcome": "allow",
                "rule_class": gd.RULE_CLASS_DANGEROUS_DELETE,
                "tool_class": "shell",
            }
        ],
    )
    assert v2q.pending_count() == 1
    guard_server.namespace_epoch = 3
    C.check_point(
        tmp_path,
        boundary="test_g6_advance",
        transport_factory=guard_server.client,
        key_store=key_store,
    )
    assert host.observed_namespace_epoch() == 3
    assert host.live_consents() == []
    assert v2q.pending_count() == 0
    assert store.policy(ACCOUNT, ORG_A).policy_gen > pol_e2.policy_gen
    # Posture memo survives namespace reset untouched!
    assert memo.path.read_bytes() == memo_bytes


# ---------------------------------------------------------------------------
# Wave 1 Remediation Regression Tests (BLOCKER-1..3, S-1..S-9, MAJOR-1..7, T-1..T-8)
# ---------------------------------------------------------------------------


def test_wave1_blocker1_real_transcript_append_message_archives_and_dangling_symlinks(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    """BLOCKER-1 / S-1: real Transcript.append_message rows (exclude_defaults=True),
    ImageContent, tool outputs, compressed .gz archives, and dangling symlinks."""

    import gzip

    from local_operator.harness.types import ImageContent, Message, TextContent
    from local_operator.session.transcript import Transcript

    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member")])
    key_store = MemoryKeyStore()
    host = _grant_org(tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["decisions"])
    install_id = host.enrolled_install_id()
    assert install_id is not None
    team_id = _create_team(tmp_path, "real-transcript-team")
    pol = WS.WorkScopeStore(tmp_path).set_selected_teams(ACCOUNT, ORG_A, [team_id])

    cases = [
        (
            "sess_real_ssn",
            Message(role="user", content=[TextContent(text="My SSN is 123-45-6789")]),
            "pii_ssn_detected",
        ),
        (
            "sess_real_aws",
            Message(role="user", content=[TextContent(text="AKIAIOSFODNN7EXAMPLE")]),
            "credential_detected",
        ),
        (
            "sess_real_private",
            Message(role="user", content=[TextContent(text="Keep this private! Do not share.")]),
            "explicit_private_marker",
        ),
        (
            "sess_real_image",
            Message(
                role="user",
                content=[
                    TextContent(text="Look at this screenshot"),
                    ImageContent(
                        data=base64.b64encode(b"fake-png").decode(), mime_type="image/png"
                    ),
                ],
            ),
            "uninspected_binary_attachment",
        ),
        (
            "sess_real_tool_token",
            Message(
                role="tool",
                tool_call_id="tc_1",
                tool_name="shell",
                content=[TextContent(text="GITHUB_TOKEN=github_pat_1234567890abcdefghijklmnop")],
            ),
            "credential_detected",
        ),
    ]

    for sid, msg, expected_reason in cases:
        sdir = _create_session_dir(tmp_path, sid)
        SS.bind_work_session(
            tmp_path,
            sid,
            account_id=ACCOUNT,
            install_id=install_id,
            tenant_id=ORG_A,
            team_id=team_id,
            policy_gen=pol.policy_gen,
        )
        # Write via REAL Transcript.append_message (uses exclude_defaults=True -> omits "type").
        asyncio.run(Transcript(sdir).append_message(msg))
        WR.ensure_work_runtime_sinks()
        with WR.active_work_session(tmp_path, sid):
            _emit_sample_decision()
        fin = WR.finish_work_session(
            tmp_path,
            sid,
            transport_factory=lambda: (guard_server.client(), ACCOUNT),
            key_store=key_store,
            enable_loopback_llm=False,
        )
        assert fin["share_state"] == "not_shared", (sid, fin)
        binding_after = SS.read_work_binding(tmp_path, sid)
        assert binding_after is not None and binding_after.reason_code == expected_reason, (
            sid,
            binding_after,
        )
    assert guard_server.ingests == []

    # Compressed .jsonl.gz archive must also be read and caught fail-closed.
    sdir_gz = _create_session_dir(tmp_path, "sess_real_gz")
    SS.bind_work_session(
        tmp_path,
        "sess_real_gz",
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=team_id,
        policy_gen=pol.policy_gen,
    )
    asyncio.run(
        Transcript(sdir_gz).append_message(
            Message(role="user", content=[TextContent(text="Keep this private!")])
        )
    )
    plain_bytes = (sdir_gz / "transcript.jsonl").read_bytes()
    (sdir_gz / "transcript.jsonl").unlink()
    (sdir_gz / "transcript.jsonl.gz").write_bytes(gzip.compress(plain_bytes))
    fin_gz = WR.finish_work_session(
        tmp_path,
        "sess_real_gz",
        transport_factory=lambda: (guard_server.client(), ACCOUNT),
        key_store=key_store,
        enable_loopback_llm=False,
    )
    assert fin_gz["share_state"] == "not_shared"
    binding_gz = SS.read_work_binding(tmp_path, "sess_real_gz")
    assert binding_gz is not None and binding_gz.reason_code == "explicit_private_marker"

    # Dangling transcript symlink MUST fail closed (never treated as empty/work_only).
    sdir_sym = _create_session_dir(tmp_path, "sess_dangling_sym")
    SS.bind_work_session(
        tmp_path,
        "sess_dangling_sym",
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=team_id,
        policy_gen=pol.policy_gen,
    )
    (sdir_sym / "transcript.jsonl").symlink_to(tmp_path / "does_not_exist.jsonl")
    msgs, _bin = SS.load_bounded_session_messages(tmp_path, "sess_dangling_sym")
    assert msgs is None
    fin_sym = WR.finish_work_session(
        tmp_path,
        "sess_dangling_sym",
        transport_factory=lambda: (guard_server.client(), ACCOUNT),
        key_store=key_store,
        enable_loopback_llm=False,
    )
    assert fin_sym["share_state"] == "not_shared"
    binding_sym = SS.read_work_binding(tmp_path, "sess_dangling_sym")
    assert binding_sym is not None and binding_sym.reason_code == "messages_unreadable"


def test_wave1_wire_limits_and_stage2_loopback_hardening(
    tmp_path: Path, guard_server: _GuardV2Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-1 (MAX_TRACES_PER_BATCH == 16), MAJOR-5 / S-6 (no silent Stage 2 truncation,
    verified preferred_model in /api/tags, IP-pinned localhost validation)."""

    import socket

    assert ingest.MAX_TRACES_PER_BATCH == 16

    # Localhost pinning + poisoned non-loopback resolution refusal.
    pinned = WS.validate_loopback_ollama_url("http://localhost:11434")
    assert pinned in ("http://127.0.0.1:11434", "http://[::1]:11434")
    assert WS.validate_loopback_ollama_url("http://[::1]:11434") == "http://[::1]:11434"
    # Restore DNS without undoing the synthetic login needed by _grant_org below.
    with monkeypatch.context() as dns:
        dns.setattr(
            socket,
            "getaddrinfo",
            lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 11434))],
        )
        with pytest.raises(WS.WorkScopeRefused) as exc_dns:
            WS.validate_loopback_ollama_url("http://localhost:11434")
        assert exc_dns.value.code == "invalid_local_checker_url"

    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member")])
    key_store = MemoryKeyStore()
    host = _grant_org(tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["decisions"])
    install_id = host.enrolled_install_id()
    assert install_id is not None
    team_id = _create_team(tmp_path, "stage2-team")
    store = WS.WorkScopeStore(tmp_path)
    pol = store.set_selected_teams(ACCOUNT, ORG_A, [team_id])
    _create_session_dir(tmp_path, "sess_stage2")
    binding = SS.bind_work_session(
        tmp_path,
        "sess_stage2",
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=team_id,
        policy_gen=pol.policy_gen,
    )

    ollama = _LoopbackOllamaServer()
    try:
        # Unknown preferred_model NOT in /api/tags fails closed (never sent unchecked).
        store.set_local_checker_config(ollama_url=ollama.url, model="nonexistent-model:latest")
        res_missing = LC.check_session(
            tmp_path,
            "sess_stage2",
            messages=[{"role": "user", "content": "Fix unit test"}],
            expected_binding=binding,
        )
        assert res_missing.verdict == LC.VERDICT_UNCERTAIN
        assert res_missing.reason_code == "local_llm_unavailable"
        assert ollama.chat_requests == []

        # Text exceeding MAX_LLM_EXCERPT_CHARS fails closed without silent middle truncation.
        store.set_local_checker_config(ollama_url=ollama.url, model="qwen2.5:1.5b")
        oversized = "a" * (LC.MAX_LLM_EXCERPT_CHARS + 500)
        res_over = LC.check_session(
            tmp_path,
            "sess_stage2",
            messages=[{"role": "user", "content": oversized}],
            expected_binding=binding,
        )
        assert res_over.verdict == LC.VERDICT_UNCERTAIN
        assert res_over.reason_code == "local_llm_exceeds_budget"
        assert ollama.chat_requests == []
    finally:
        ollama.close()


def test_wave1_security_hardening_symlinks_seals_uploader_reports_insights_provenance(
    tmp_path: Path, guard_server: _GuardV2Server
) -> None:
    """S-2, MINOR-2, S-3, S-4, S-7, S-8, S-9, MAJOR-1, MAJOR-2, MAJOR-4, MAJOR-6."""

    from local_operator import fork as fork_mod
    from local_operator.mobile import peer_send
    from local_operator.tools import guard_tool

    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "admin")])
    key_store = MemoryKeyStore()
    guard_server.namespace_epoch = 2
    guard_server.offers[ORG_A] = _offer_dict(
        ORG_A, "Org Alpha", ["decisions", "reports", "review_cycles"]
    )
    C.check_point(
        tmp_path,
        boundary="wave1_sec",
        transport_factory=guard_server.client,
        key_store=key_store,
    )
    host = C.GuardConsentHost(
        tmp_path, transport=guard_server.client(), key_store=key_store, mirror=False
    )
    assert host.accept(ORG_A, 1, capability=True, signature=None, source="tui").status == "granted"
    install_id = host.enrolled_install_id()
    assert install_id is not None

    # S-4 / MAJOR-6: GuardReports.confirm_and_send removed.
    assert not hasattr(reports.GuardReports, "confirm_and_send")

    # S-2: Symlinked session directory fails closed (is_session_sealed == True, binding None).
    real_target = tmp_path / "external_dir"
    real_target.mkdir()
    (tmp_path / "sessions").mkdir(parents=True, exist_ok=True)
    (tmp_path / "sessions" / "sess_sym_dir").symlink_to(real_target)
    assert SS.is_session_sealed(tmp_path, "sess_sym_dir") is True
    assert SS.read_work_binding(tmp_path, "sess_sym_dir") is None

    # MINOR-2: Finishing an UNSHARED session does NOT create .guard-sealed.
    _create_session_dir(tmp_path, "sess_unshared_fin")
    fin_unshared = WR.finish_work_session(tmp_path, "sess_unshared_fin", enable_loopback_llm=False)
    assert fin_unshared["sealed"] is False
    assert fin_unshared["share_state"] == "unshared"
    assert not (tmp_path / "sessions" / "sess_unshared_fin" / ".guard-sealed").exists()

    # S-9: Active running turn refuses Finish without sealing.
    team_id = _create_team(tmp_path, "sec-team")
    store = WS.WorkScopeStore(tmp_path)
    pol = store.set_selected_teams(ACCOUNT, ORG_A, [team_id])
    _create_session_dir(tmp_path, "sess_running")
    SS.bind_work_session(
        tmp_path,
        "sess_running",
        account_id=ACCOUNT,
        install_id=install_id,
        tenant_id=ORG_A,
        team_id=team_id,
        policy_gen=pol.policy_gen,
    )
    WR.enter_work_turn(tmp_path, "sess_running")
    try:
        with pytest.raises(SS.SessionScopeError) as exc_run:
            WR.finish_work_session(tmp_path, "sess_running", enable_loopback_llm=False)
        assert exc_run.value.code == "session_turn_in_progress"
        assert SS.is_session_sealed(tmp_path, "sess_running") is False
    finally:
        WR.exit_work_turn(tmp_path, "sess_running")

    # MAJOR-4: Pre-existing review rounds on first observation are skipped, never emitted.
    with WR.active_work_session(tmp_path, "sess_running"):
        WR.record_attributed_review_cycle(
            {
                "key": "pr#preexisting",
                "state": "open",
                "convention": {"pieces": {"c1": [{"lane": "agent", "kind": "review", "round": 1}]}},
            }
        )
        emitted = WR.record_attributed_review_cycle(
            {
                "key": "pr#preexisting",
                "state": "merged",
                "convention": {
                    "pieces": {
                        "c1": [{"lane": "agent", "kind": "review", "round": 1}],
                        "c2": [{"lane": "agent", "kind": "review", "round": 2}],
                    }
                },
            }
        )
        assert emitted is None

    # MAJOR-6: report_draft refused inside active unshared/private session.
    orig_guard_cfg = guard_tool._config_dir
    guard_tool._config_dir = lambda: tmp_path  # type: ignore[assignment]
    try:
        with WR.active_work_session(tmp_path, "sess_unshared_fin"):
            res_unshared_draft = asyncio.run(
                guard_tool.execute_guard("tc_draft", {"action": "report_draft", "kind": "other"})
            )
            assert res_unshared_draft.is_error is True
            assert res_unshared_draft.details is not None
            assert res_unshared_draft.details.get("code") == "guard_report_unshared_session"
            assert reports.GuardReports(tmp_path).drafts() == []
    finally:
        guard_tool._config_dir = orig_guard_cfg

    # S-3 / MAJOR-3: WorkV2Uploader fails closed when bearer_account is None.
    assert SS.seal_work_session(tmp_path, "sess_running")
    V2Q.GuardV2Queue(tmp_path).promote(
        account_id=ACCOUNT,
        tenant_id=ORG_A,
        install_id=install_id,
        team_id=team_id,
        policy_gen=pol.policy_gen,
        session_id="sess_running",
        decisions=[
            {
                "record_id": _sample_decision().record_id,
                "schema": gd.DECISION_SCHEMA,
                "day": "2026-12-01",
                "outcome": "allow",
                "rule_class": gd.RULE_CLASS_DANGEROUS_DELETE,
                "tool_class": "shell",
            }
        ],
    )
    up_none = WR.WorkV2Uploader(
        tmp_path,
        transport_factory=lambda: (guard_server.client(), None),
        key_store=key_store,
    )
    rep_none = up_none.flush_destination(ACCOUNT, ORG_A, install_id)
    assert rep_none.skipped == "account_mismatch"
    assert guard_server.ingests == []

    # MAJOR-2: peer_send._spool_quiet_note refuses sealed sessions; fork preserves .guard-private.
    monkeypatch_orig_cfg = peer_send.config_dir
    peer_send.config_dir = lambda: tmp_path  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="read-only"):
            asyncio.run(
                peer_send._spool_quiet_note(
                    "sess_running", text="hi", mode="mailbox", sender={"name": "peer"}
                )
            )
    finally:
        peer_send.config_dir = monkeypatch_orig_cfg

    parent_priv = _create_session_dir(
        tmp_path, "sess_priv_parent", [{"id": "m1", "role": "user", "content": "secret"}]
    )
    assert temp_mod.mark_guard_private(
        tmp_path, "sess_priv_parent", expected_session_dir=parent_priv
    )
    fork_id = fork_mod.fork_session(tmp_path, "sess_priv_parent")
    assert not temp_mod.guard_privacy_markers_absent(
        tmp_path, fork_id, expected_session_dir=tmp_path / "sessions" / fork_id
    )

    # S-7: Insights receipt rejects non-Console, http, or query-bearing URLs.
    for bad_url in (
        "https://evil.example/guard/open/ins_1",
        "http://console.radienthq.com/guard/open/ins_1",
        "https://console.radienthq.com/guard/open/ins_1?next=https://evil.example",
        "https://console.radienthq.com/guard/open/ins_1\nInjected",
    ):
        guard_server.insights_url_override = bad_url
        with pytest.raises(surface.GuardInsightsRefused) as exc_url:
            surface.request_insights_receipt(tmp_path, ORG_A, transport=guard_server.client())
        assert exc_url.value.code == "guard_insights_invalid", bad_url
    guard_server.insights_url_override = None

    # S-4: Reports reject mismatched server epoch, bad confirm_deadline, and mid-send revoke.
    guard_server.report_epoch_override = 99
    with pytest.raises(reports.GuardReportRefused) as exc_ep:
        reports.send_settings_report(
            tmp_path,
            ORG_A,
            "other",
            capability=True,
            signature=None,
            surface="tui",
            transport=guard_server.client(),
            key_store=key_store,
        )
    assert exc_ep.value.code == "guard_namespace_epoch_mismatch"
    assert guard_server.report_consumes == []
    guard_server.report_epoch_override = None

    guard_server.report_deadline_override = "not-a-timestamp"
    with pytest.raises(reports.GuardReportRefused) as exc_dl:
        reports.send_settings_report(
            tmp_path,
            ORG_A,
            "other",
            capability=True,
            signature=None,
            surface="tui",
            transport=guard_server.client(),
            key_store=key_store,
        )
    assert exc_dl.value.code == "guard_report_action_expired"
    assert guard_server.report_consumes == []
    guard_server.report_deadline_override = None

    # Revoke consent between Step 1 and Step 2 -> stops before consume.
    guard_server.on_report_action_created = lambda: host.observe_console_revoke(
        ORG_A, namespace_epoch=2
    )
    try:
        with pytest.raises(reports.GuardReportRefused) as exc_rev:
            reports.send_settings_report(
                tmp_path,
                ORG_A,
                "other",
                capability=True,
                signature=None,
                surface="tui",
                transport=guard_server.client(),
                key_store=key_store,
            )
        assert exc_rev.value.code == "guard_not_sharing"
        assert guard_server.report_consumes == []
    finally:
        guard_server.on_report_action_created = None

    # S-8 / MAJOR-1: Corrupt hub provenance baseline fails closed (never downgraded to local).
    corrupt_team = _create_team(tmp_path, "corrupt-org-team")
    bdir = hub_prov.baselines_dir(tmp_path)
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / f"team-{corrupt_team}.json").write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(WS.WorkScopeRefused) as exc_prov:
        store.set_selected_teams(ACCOUNT, ORG_A, [corrupt_team])
    assert exc_prov.value.code == "guard_team_provenance_unverified"
    assert not any(t.id == corrupt_team for t in store.resolve_teams(ACCOUNT, ORG_A))


def test_wave1_tui_guard_work_screen_narrow_markup_focus_multiorg_and_report_modal(
    tmp_path: Path, guard_server: _GuardV2Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-1..T-8: 60x20 & 80x24 narrow fit, bracketed team names, focus restore,
    multi-org switching, quoted /guard work parsing, and explicit 2-step report modal."""

    from textual.app import App
    from textual.widgets import Button

    from local_operator.hub_org import eligibility

    # T-6: Quoted multi-word org and team names parse via shlex.
    assert parse_guard_work_command('work start "Acme Corp" "Platform Team"') == (
        "work_start",
        ["Acme Corp", "Platform Team"],
    )

    _write_org_hub_record(tmp_path, [(ORG_A, "Org Alpha", "member"), (ORG_B, "Org Beta", "member")])
    key_store = MemoryKeyStore()
    _grant_org(tmp_path, guard_server, key_store, ORG_A, "Org Alpha", ["decisions", "reports"])
    _grant_org(tmp_path, guard_server, key_store, ORG_B, "Org Beta", ["decisions", "reports"])
    monkeypatch.setattr(C, "default_transport", lambda _r: guard_server.client())
    monkeypatch.setattr(
        eligibility, "person_client", lambda _r, _b=None: (guard_server.client(), ACCOUNT)
    )
    monkeypatch.setattr("local_operator.guard.install_key.default_store", lambda _r: key_store)

    # T-2: Team with Rich-markup brackets in its display label renders cleanly with [ ]/[x].
    bracket_team = TeamRegistry(tmp_path).create_team(
        TeamEditFields(name="alpha-team", label="[alpha]", description="Team alpha")
    )
    assert bracket_team.id

    clock_val = [100.0]

    class _HostApp(App[None]):
        def on_mount(self) -> None:
            self.push_screen(GuardWorkScreen(tmp_path, can_answer=True, clock=lambda: clock_val[0]))

    async def _drive() -> None:
        app = _HostApp()
        async with app.run_test(size=(60, 20)) as pilot:
            await pilot.pause()
            scr = app.screen
            assert isinstance(scr, GuardWorkScreen)
            # T-1: Footer holds at most 2 buttons (Switch org & Send a report… live in #guard-body).
            assert len(list(scr.query("#guard-buttons Button"))) <= 2
            assert scr.query_one("#guard-body #guard-work-next-org", Button)
            assert scr.query_one("#guard-body #guard-work-report-open", Button)
            # T-2: Team button label preserves [ ] and [alpha] literally without MarkupError.
            team_btn = scr.query_one("#guard-work-team-0", Button)
            assert "[ ] [alpha]" in str(team_btn.label)

            # T-3: Toggle team -> updates to [x] and restores focus to #guard-work-team-0.
            clock_val[0] += 1.0
            team_btn.press()
            for _ in range(5):
                await pilot.pause()
            assert "[x] [alpha]" in str(scr.query_one("#guard-work-team-0", Button).label)
            assert app.focused is not None and app.focused.id == "guard-work-team-0"

            # T-7: Switch org button moves to ORG_B.
            clock_val[0] += 1.0
            scr.query_one("#guard-work-next-org", Button).press()
            for _ in range(5):
                await pilot.pause()
            assert scr._tenant == ORG_B

            # T-5: Explicit two-step report modal with all 3 kinds and safe default focus.
            clock_val[0] += 1.0
            scr.query_one("#guard-work-report-open", Button).press()
            for _ in range(5):
                await pilot.pause()
            assert scr._report_step is True
            assert app.focused is not None and app.focused.id == "guard-work-report-cancel"
            for kind_key in ("credential_exposure", "excessive_guardrail", "other"):
                assert scr.query_one(f"#guard-work-kind-{kind_key}", Button)
            # Select "other" and confirm send -> real signed 2-step report hits server!
            clock_val[0] += 1.0
            scr.query_one("#guard-work-kind-other", Button).press()
            for _ in range(5):
                await pilot.pause()
            clock_val[0] += 1.0
            scr.query_one("#guard-work-report-confirm", Button).press()
            for _ in range(6):
                await pilot.pause()
            assert scr._report_step is False
            assert len(guard_server.report_consumes) == 1
            assert guard_server.report_actions[-1]["payload"]["kind"] == "other"
            assert guard_server.report_actions[-1]["payload"]["tenant"] == ORG_B

    asyncio.run(_drive())


@pytest.mark.parametrize("size", [(60, 20), (80, 24)])
@pytest.mark.parametrize("org_count", [1, 2])
def test_wave2_t1_guard_work_screen_styled_geometry_no_clipping(
    tmp_path: Path,
    guard_server: _GuardV2Server,
    size: tuple[int, int],
    org_count: int,
) -> None:
    """T-1: Real ``local_operator.tcss`` + lop palette at 60x20 and 80x24 with 1 and 2 orgs —
    every footer button in ``#guard-buttons`` stays strictly inside ``.guard-card`` & viewport."""

    from textual.app import App
    from textual.widgets import Button

    from local_operator.tui.widgets import guard_view

    orgs = [(ORG_A, "Org Alpha", "member")]
    if org_count == 2:
        orgs.append((ORG_B, "Org Beta", "member"))
    _write_org_hub_record(tmp_path, orgs)
    key_store = MemoryKeyStore()
    for tid, name, _role in orgs:
        _grant_org(tmp_path, guard_server, key_store, tid, name, ["decisions", "reports"])
    _create_team(tmp_path, "platform-eng")
    _create_team(tmp_path, "security-ops")

    clock_val = [100.0]

    class _Styled(App[None]):
        CSS_PATH = str(Path(guard_view.__file__).parents[1] / "local_operator.tcss")

        def get_css_variables(self) -> dict[str, str]:
            from local_operator.tui.theme import tcss_variable_map

            return {**super().get_css_variables(), **tcss_variable_map()}

        def on_mount(self) -> None:
            self.push_screen(GuardWorkScreen(tmp_path, can_answer=True, clock=lambda: clock_val[0]))

    async def _check() -> None:
        vp_w, vp_h = size
        app = _Styled()
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await pilot.pause()
            scr = app.screen
            assert isinstance(scr, GuardWorkScreen)
            card = scr.query_one(".guard-card")
            footer_btns = list(scr.query("#guard-buttons Button"))
            assert 1 <= len(footer_btns) <= 2
            for btn in footer_btns:
                reg = btn.region
                assert reg.width > 0 and reg.height > 0, (btn.id, reg)
                assert reg.x >= card.region.x and reg.right <= card.region.right, (
                    btn.id,
                    reg,
                    card.region,
                )
                assert reg.y >= card.region.y and reg.bottom <= card.region.bottom, (
                    btn.id,
                    reg,
                    card.region,
                )
                assert reg.right <= vp_w and reg.bottom <= vp_h, (btn.id, reg, size)

            # Also verify the report-confirmation sub-view footer fits with zero clipping.
            clock_val[0] += 1.0
            scr.query_one("#guard-body #guard-work-report-open", Button).press()
            for _ in range(5):
                await pilot.pause()
            card = scr.query_one(".guard-card")
            report_footer_btns = list(scr.query("#guard-buttons Button"))
            assert len(report_footer_btns) == 2
            for btn in report_footer_btns:
                reg = btn.region
                assert reg.width > 0 and reg.height > 0, (btn.id, reg)
                assert reg.x >= card.region.x and reg.right <= card.region.right, (
                    btn.id,
                    reg,
                    card.region,
                )
                assert reg.y >= card.region.y and reg.bottom <= card.region.bottom, (
                    btn.id,
                    reg,
                    card.region,
                )
                assert reg.right <= vp_w and reg.bottom <= vp_h, (btn.id, reg, size)

    asyncio.run(_check())
