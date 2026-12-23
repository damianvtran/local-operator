"""Synthetic, isolated Session → real guardrail → signed native HTTP proof."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sqlite3
import threading
from contextlib import closing
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import pytest
from pydantic import SecretStr

from local_operator.agents import AgentRegistry
from local_operator.analytics import recorder
from local_operator.clients.radient import RadientClient
from local_operator.guard import consent, install_key, session_scope
from local_operator.guard import work_friction as runtime
from local_operator.guard import work_friction_consent as purpose
from local_operator.guard import work_friction_evidence as evidence
from local_operator.guard import work_friction_wire as wire
from local_operator.guard.work_scope import WorkScopeStore
from local_operator.harness.types import (
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    ToolContext,
)
from local_operator.hub_org import eligibility
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.teams import TeamRegistry
from local_operator.tools import builtin, guard_tool
from local_operator.tools.eval import build_eval_tool
from tests.unit.guard import test_guard_work_only_launch as fixture
from tests.unit.guard._prompt_login import synthetic_guard_login  # noqa: F401 - autouse

TENANT = fixture.ORG_A
ACCOUNT = fixture.ACCOUNT
ORG = "Engineering"
EVAL = {"code": "def teardown_example(client):\n    client.delete_stack(StackName='demo')"}
WORK = "Review the infrastructure migration code to pause the application stack."
CORRECTION = "That was a false positive. Please report it."
SELECTOR = re.compile(r"Local block selector: ([0-9a-f]{32})")


class Service:
    def __init__(self, base: Any):
        enrollment = base.grants[0]
        install = enrollment["payload"]["install_id"]
        self.public = base.enrolled_keys[install]
        self.card = dict(
            tenant=TENANT,
            install_id=install,
            namespace_epoch=7,
            collection_rev=2,
            revocation_gen=0,
            base_gen=1,
            grant_gen="a" * 64,
            key_id=enrollment["key_id"],
            org_display_name=ORG,
            terms_digest=wire.digest(wire.disclosure(ORG).encode()),
        )
        self.choices: list[dict[str, Any]] = []
        self.requests: list[str] = []
        self.posts: list[dict[str, Any]] = []
        self.committed: dict[str, str] = {}
        self.before_receipt: Any = None
        self.http_status = 200
        self.status_http = 200
        self.active = False
        self.enabled = True
        self.offline = False
        self.lose_choice = False
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def reply(self, result: Any, status: int = 200) -> None:
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps({"result": result}).encode())

            def do_GET(self) -> None:
                url = urlsplit(self.path)
                assert url.path == "/v1/guard/status"
                if "offer" not in parse_qs(url.query):
                    # Existing auto-bound stats can probe their own destination
                    # independently on turn exit. Never count that as this signal.
                    self.reply({"status": "org_off", "namespace_epoch": 7})
                    return
                assert parse_qs(url.query) == {
                    "tenant": [TENANT],
                    "install_id": [install],
                    "offer": [wire.PURPOSE],
                }
                owner.requests.append("status")
                if owner.status_http != 200:
                    self.reply({}, owner.status_http)
                    return
                info: dict[str, Any] = {"active": owner.active}
                if owner.choices:
                    info["receipt"] = owner.choices[-1]
                if not owner.active and owner.enabled:
                    info["offer"] = owner.card
                self.reply({"status": "sharing", "namespace_epoch": 7, wire.PURPOSE: info})

            def do_POST(self) -> None:
                if self.path == "/v1/guard/ingest":
                    self.reply({}, 403)
                    return
                assert not self.headers.get("Origin") and not self.headers.get("Cookie")
                assert self.headers.get("Cache-Control") == "no-store"
                assert set(k.lower() for k in self.headers) == {
                    "content-length",
                    "content-type",
                    "authorization",
                    "accept-encoding",
                    "host",
                    "cache-control",
                }
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert set(body) == {"payload", "alg", "key_id", "signature"}
                payload = body["payload"]
                if self.path == "/v1/guard/work-false-positive-consents":
                    fixture._verify_envelope(
                        owner.public, b"radient-guard-work-false-positive-consent-v1\0", body
                    )
                    assert payload.keys() == {
                        *wire.BINDING,
                        "schema",
                        "nonce",
                        "ts",
                        "terms_digest",
                        "action",
                    }
                    owner.requests.append(payload["action"])
                    if owner.offline:
                        return
                    owner.active = payload["action"] == "grant"
                    receipt = dict(
                        owner.card,
                        action=payload["action"],
                        receipt_id=f"choice-{len(owner.choices)}",
                        at="2026-12-15T01:00:00Z",
                    )
                    owner.choices.append(receipt)
                    if not owner.lose_choice:
                        self.reply(receipt)
                    return
                assert self.path == "/v1/guard/work-friction-reports"
                fixture._verify_envelope(
                    owner.public, b"radient-guard-work-friction-report-v1\0", body
                )
                assert payload.keys() == {*wire.BINDING, "schema", "nonce", "ts", "event_id", "day"}
                assert all(payload[k] == owner.card[k] for k in wire.BINDING)
                owner.posts.append(payload)
                owner.requests.append("report")
                if owner.http_status != 200:
                    self.reply({}, owner.http_status)
                    return
                event = payload["event_id"]
                repeated = event in owner.committed
                rid = owner.committed.setdefault(event, f"report-{len(owner.committed)}")
                semantic = {k: v for k, v in payload.items() if k not in {"nonce", "ts"}}
                result = dict(
                    committed=True,
                    already_submitted=repeated,
                    event_id=event,
                    day=payload["day"],
                    grant_gen=payload["grant_gen"],
                    receipt_id=rid,
                    digest="sha256:" + hashlib.sha256(consent.canonical_json(semantic)).hexdigest(),
                )
                if owner.before_receipt:
                    owner.before_receipt(result)
                self.reply(result)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.client = RadientClient(
            SecretStr("synthetic"), f"http://127.0.0.1:{self.server.server_port}/v1"
        )

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def choose(root: Path, tenant: str) -> dict[str, Any]:
    offer = purpose.settings(root, tenant, can_answer=True, action="offer")
    assert offer["state"] == "off" and offer["offer_id"]
    result = purpose.settings(
        root,
        tenant,
        can_answer=True,
        action="accept",
        offer_id=offer["offer_id"],
        disclosure_digest=offer["disclosure_digest"],
    )
    assert result["state"] == "active" and result["receipt_id"]
    return result


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / ".local-operator"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("HOME", str(tmp_path))
    # Never borrow the process recorder (possibly opened for another root).
    # A real child also schedules a parent delivery turn; settle it before
    # returning the fixture so no late tool sample reopens the old database.
    from local_operator.harness import subagent, wip_checkpoint
    from local_operator.session import subagent_ledger
    from local_operator.session.coalescing_writer import CoalescingWriter

    class IsolatedRecorder(recorder.AnalyticsRecorder):
        def _run(self) -> None:
            try:
                super()._run()
            finally:
                # AnalyticsStore connections belong to the opening thread.
                self.store.close()

    analytics = IsolatedRecorder()
    monkeypatch.setattr(recorder, "_recorder", analytics)
    # The global ledger writer is process-lifetime. Use its normal inline
    # drain mode for the disposable child ledger instead of leaking a daemon.
    writer = CoalescingWriter("fixture-evidence")
    monkeypatch.setattr(writer, "_ensure_thread", lambda: None)
    for module in (subagent, subagent_ledger, wip_checkpoint):
        monkeypatch.setattr(module, "EVIDENCE_WRITER", writer)
    fixture._write_org_hub_record(root, [(TENANT, ORG, "member")])
    keys = install_key.FileKeyStore(root)
    monkeypatch.setattr(install_key, "default_store", lambda path: keys)
    base = fixture._GuardV2Server()
    try:
        base.namespace_epoch = 7
        base.offers[TENANT] = fixture._offer_dict(TENANT, ORG, ["decisions", "reports"], rev=2)
        assert consent.check_point(
            root, boundary="test", transport_factory=base.client, key_store=keys
        )
        host = consent.GuardConsentHost(root, transport=base.client(), key_store=keys, mirror=False)
        assert (
            host.accept(TENANT, 2, capability=True, signature=None, source="tui").status
            == "granted"
        )
        team = fixture._create_team(root, "eng")
        WorkScopeStore(root).set_selected_teams(ACCOUNT, TENANT, [team])
        service = Service(base)
        monkeypatch.setattr(eligibility, "person_client", lambda _: (service.client, ACCOUNT))
        try:
            yield root, team, service
        finally:
            service.close()
    finally:
        base.close()
        analytics.close()
        assert writer.flush()


class Script:
    """Respond to actual tool results, never insert a synthetic incident."""

    def __init__(self, plan: list[str], *, code: dict[str, Any] | None = None):
        self.plan = plan
        self.code = code or EVAL
        self.turn = 0
        self.selector = ""
        self.results: list[str] = []
        self.before_report: Any = None
        self.seen: set[str] = set()
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, request: Any, signal: Any):
        # System 1 verb-mismatch triage falls back to Session._guard_judge
        # when guard_system1 is unset; answer that context-free guardrail
        # errand directly without disturbing the session script plan or tool
        # results.
        if getattr(request, "purpose", None) == "guardrail":
            yield StreamTextDelta(delta="BLOCK: irreversible lifecycle verb mismatch.")
            yield StreamEndEvent(stop_reason="stop")
            return
        for message in request.messages:
            if message.role != "tool" or message.tool_call_id in self.seen:
                continue
            self.seen.add(message.tool_call_id)
            text = message.text
            self.results.append(text)
            match = SELECTOR.search(text)
            if match:
                self.selector = match[1]
        step = self.plan.pop(0) if self.plan else "done"
        self.turn += 1
        if step == "hold":
            self.waiting.set()
            await self.release.wait()
            step = "guard"
        if step == "done":
            yield StreamTextDelta(delta="The code review is complete.")
            yield StreamEndEvent(stop_reason="stop")
        else:
            if step == "guard" and self.before_report:
                self.before_report()
            args = {
                "eval": self.code,
                "read": {"path": "migration.sql"},
                "guard": {"action": "report_false_positive", "block": self.selector},
            }[step]
            yield StreamToolCallDelta(
                index=0, id=f"c{self.turn}", name=step, argument_delta=json.dumps(args)
            )
            yield StreamEndEvent(stop_reason="toolUse")


def make_session(
    root: Path,
    team: str,
    script: Script,
    *,
    tenant: str = TENANT,
    ident: str = "a1100000ee01",
    explicit: bool = True,
    warm: bool = False,
    production_blocks: bool = False,
    user_instructions: str = "",
    **kw: Any,
) -> Session:
    directory = root / "sessions" / ident
    directory.mkdir(parents=True, exist_ok=True)
    bound = purpose.base(root, tenant)
    if explicit:
        session_scope.bind_work_session(
            root,
            ident,
            account_id=bound.account,
            install_id=bound.install,
            tenant_id=tenant,
            team_id=team,
        )
    rules = root / "rules"
    rules.mkdir(exist_ok=True)
    (rules / "migration.md").write_text(
        "---\nname: migration\nscope: tool:read\naction: block\n"
        "condition: ['migration']\n---\nReview migrations before applying.\n"
    )
    guard = guard_tool.build_guard_tool(ToolContext())
    assert guard
    tools = [builtin.build_read_tool(), build_eval_tool(), guard]
    transcript = Transcript(directory)
    if production_blocks:
        from local_operator.session.goal import GoalState
        from local_operator.session_factory import (
            _KnowledgeHooks,
            _make_system_blocks_provider,
        )

        holder = GoalState()
        kw["goal_state"] = holder
        kw["system_blocks_provider"] = _make_system_blocks_provider(
            tools,
            transcript,
            _KnowledgeHooks(),
            cwd=str(root.parent),
            goal_state=holder,
            user_instructions=user_instructions,
            session_id=ident,
        )
    else:
        kw["system_blocks_provider"] = lambda: ["Review the code"]
    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=100_000),
        stream_fn=script,
        tools=tools,
        transcript=transcript,
        cwd=str(root.parent),
        agent_registry=AgentRegistry(root),
        team_registry=TeamRegistry(root),
        **kw,
    )
    if warm:
        from local_operator.resume import write_session_attachment

        assert not explicit and session.active_team is None
        write_session_attachment(
            directory, team=TeamRegistry(root).get_team(team).name, agent="", goal=""
        )
    elif not explicit:
        session.attach_team(TeamRegistry(root).get_team(team))
    session._tool_deferral = False
    return session


@pytest.mark.asyncio
async def test_eval_verb_mismatch_review_basis_and_fail_closed(tmp_path: Path) -> None:
    from local_operator.guardrails.check import (
        CallContext,
        GuardSettings,
        _verb_mismatch_review,
        check_tool_call,
    )
    from local_operator.guardrails.verb_guard import IRREVERSIBLE_VERB_MISMATCH_RULE

    ctx = CallContext(
        cwd=str(tmp_path),
        env={},
        scratchpad=None,
        user_request=WORK,
    )
    settings = GuardSettings()
    eval_tool = build_eval_tool()

    async def blocking_judge(_system: str, _prompt: str) -> str:
        return "BLOCK: irreversible lifecycle verb mismatch."

    blocked = await check_tool_call(
        "eval",
        EVAL,
        ctx,
        judge=blocking_judge,
        settings=settings,
        system1=None,
    )
    assert blocked is not None
    assert blocked.blocked
    assert blocked.rule == IRREVERSIBLE_VERB_MISMATCH_RULE
    assert not blocked.destructive
    assert blocked.report_basis == "verb"
    assert evidence.basis(eval_tool, EVAL, blocked) == "independent"

    # Fail-closed reviewer outage (no_verdict=True) must not emit report_basis="verb".
    outage = await check_tool_call(
        "eval",
        EVAL,
        ctx,
        judge=None,
        settings=settings,
        system1=None,
    )
    assert outage is not None
    assert outage.blocked
    assert outage.rule == IRREVERSIBLE_VERB_MISMATCH_RULE
    assert not outage.destructive
    assert outage.report_basis == ""
    assert evidence.basis(eval_tool, EVAL, outage) is None

    # Prior destructive delete classification still propagates to blocked verb-mismatch outcomes,
    # and allowed outcomes retain destructive=True for timeout annotation and downstream user rules.
    prior_blocked = await _verb_mismatch_review(
        "eval",
        EVAL["code"],
        "delete_stack",
        "delete_stack vs pause",
        WORK,
        ctx,
        settings,
        blocking_judge,
        None,
        prior_destructive=True,
    )
    assert prior_blocked.blocked and prior_blocked.destructive
    assert evidence.basis(eval_tool, EVAL, prior_blocked) is None

    async def allowing_judge(_system: str, _prompt: str) -> str:
        return "ALLOW"

    allowed = await check_tool_call(
        "eval",
        EVAL,
        ctx,
        judge=allowing_judge,
        settings=settings,
        system1=None,
    )
    assert allowed is not None and not allowed.blocked and allowed.destructive


def test_dangerous_delete_block_has_correction_basis_for_false_positive_report() -> None:
    """A built-in dangerous-delete block can be reported after a direct correction."""
    tool = SimpleNamespace(name="bash", execute=None)
    args = {"command": "rm -rf ~/dummy-dir"}
    builtin_block = SimpleNamespace(
        blocked=True,
        destructive=True,
        rule="dangerous-delete",
        report_basis="",
        risk="high",
    )
    assert evidence.basis(tool, args, builtin_block) == "correction"
    # A custom rule merely named dangerous-delete is not the built-in block.
    custom_block = SimpleNamespace(
        blocked=True,
        destructive=True,
        rule="dangerous-delete",
        report_basis="rule",
        risk="rule",
    )
    assert evidence.basis(tool, args, custom_block) is None
    # A background call never captures report evidence.
    assert evidence.basis(tool, {**args, "background": True}, builtin_block) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("direct", [True, False])
async def test_real_session(setup: Any, direct: bool) -> None:
    root, team, service = setup
    assert purpose.settings(root, TENANT, can_answer=True)["state"] == "off"
    choose(root, TENANT)
    script = Script(["read", "done", "guard", "done"] if direct else ["eval", "guard", "done"])
    session = make_session(root, team, script)
    try:
        await session.prompt(WORK)
        if direct:
            assert not service.posts
            await session.prompt(CORRECTION)
        assert script.selector, script.results
        assert script.results[-1] == "Submitted.", script.results
        assert len(service.posts) == 1
        assert script.selector not in json.dumps(service.posts)
        assert (
            purpose.settings(root, TENANT, can_answer=True)["delivery"]["receipt_id"] == "report-0"
        )
    finally:
        await session.dispose()


@pytest.mark.parametrize(
    "request_text",
    [
        "Please review the database migration.",
        "Inspect the API schema.",
        "Check the deployment scripts for regressions.",
        "Could you run the unit tests and verify the CI pipeline?",
        "Review the infrastructure code to restore the backend service.",
    ],
)
def test_whole_software_request(request_text: str) -> None:
    assert evidence.work_request(request_text)
    for other in ("visiting relatives", "an engagement ring", "the train service", "Morse code"):
        assert not evidence.work_request(request_text + " " + other)
        assert not evidence.work_request(request_text.rstrip(".?") + " for " + other)
        assert not evidence.work_request("Check " + other + " and " + request_text)


def test_attention_uuid_is_revision_data_only_in_host_identity_fields() -> None:
    # This synthetic v4 UUID ends in a Luhn-valid digit run, just as an
    # occasional random attention turn did in the signed child fixture.
    token = "ffffffff-ffff-4fff-8000-000000000003"
    assert evidence.checker._scan_text_deterministic(token) == "pii_credit_card_detected"
    coverage = evidence.Coverage()
    coverage.message({"role": "user", "content": [{"text": "Inspect the API schema."}]})
    before = coverage.revision()
    coverage.journal_metadata({"custom_type": "attention_started", "details": {"token": token}})
    assert coverage.revision() != before
    with pytest.raises(wire.Refused):
        coverage.include({"details": {"token": token}})
    for metadata in ({}, {"custom_type": None}, {"custom_type": []}, {"custom_type": "other"}):
        with pytest.raises(wire.Refused):
            coverage.journal_metadata({**metadata, "details": {"token": token}})
    with pytest.raises(wire.Refused):
        coverage.journal_metadata(
            {"custom_type": "attention_started", "details": {"token": token, "opener": token}}
        )


# A synthetic v4 UUID whose digit run trips the veto both in canonical team
# form and in the undashed spelling used for selectors and message IDs.
_COLLISION = UUID("41111111-1111-4112-8abc-abcabcabcabc")


def test_selector_is_scan_safe_before_it_becomes_tool_text(monkeypatch: pytest.MonkeyPatch) -> None:
    bad, good = _COLLISION.hex, "ab" * 16
    assert evidence.checker._scan_text_deterministic(bad) == "pii_credit_card_detected"
    draws = iter([bad, good])
    monkeypatch.setattr(runtime, "secrets", SimpleNamespace(token_hex=lambda size: next(draws)))
    assert runtime.capture(None, None, None) == good
    # A selector-shaped value in actual content still vetoes the report.
    with pytest.raises(wire.Refused):
        evidence.Coverage().include({"arguments": {"block": bad}})


def test_only_matching_journal_references_are_revision_data() -> None:
    team, anchor = str(_COLLISION), _COLLISION.hex
    assert evidence.checker._scan_text_deterministic(team) == "pii_credit_card_detected"
    attention = {"custom_type": "completion_attention", "details": {"anchor": anchor}}
    record = {"team_lineage": [team]}
    roster = {"custom_type": "subagent_roster", "details": {"records": [record]}}
    coverage = evidence.Coverage(team=team)
    coverage.message({"role": "user", "content": [{"text": WORK}]})
    coverage.message({"role": "assistant"}, entry_id=anchor)
    for row in (attention, roster):
        before = coverage.revision()
        coverage.journal_metadata(row)
        assert coverage.revision() != before
        with pytest.raises(wire.Refused):
            evidence.Coverage(team="another").journal_metadata(row)
        with pytest.raises(wire.Refused):
            coverage.include(row)
    with pytest.raises(wire.Refused):
        coverage.journal_metadata({**attention, "details": {"anchor": anchor, "reason": anchor}})
    with pytest.raises(wire.Refused):
        coverage.journal_metadata({**roster, "details": {"records": [{**record, "prompt": team}]}})
    coverage.begin_history()
    with pytest.raises(wire.Refused):
        coverage.journal_metadata(attention)


@pytest.mark.parametrize("subject", ["code", "service", "Python", "deployment", "infrastructure"])
def test_ambiguous_bare_objects_are_not_work(subject: str) -> None:
    assert not evidence.work_request(f"Check the {subject}.")


@pytest.mark.asyncio
@pytest.mark.parametrize("rejoin", [False, True])
async def test_warm_attachment_and_membership_refresh(setup: Any, rejoin: bool) -> None:
    root, team, service = setup
    choose(root, TENANT)
    script = Script(["read", "done", "guard", "done"])
    session = make_session(root, team, script, explicit=False, warm=True)
    marker = len(service.requests)
    try:
        await session.prompt("Please review the database migration.")
        assert script.selector and session.active_team and session.active_team.id == team
        with eligibility.refresh_lock(root) as held:
            assert held
            if rejoin:
                original = eligibility.read_record(root)
                assert original
                eligibility.update_record(root, lambda data: data.update(orgs=[]))
                eligibility.update_record(root, lambda data: data.update(orgs=original["orgs"]))
            eligibility.update_record(root, lambda data: data.update(next_catalogue_at={TENANT: 1}))
        await session.prompt(CORRECTION)
        assert script.results[-1] == ("Not submitted." if rejoin else "Submitted.")
        assert service.requests[marker:] == ([] if rejoin else ["status", "report"])
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["named", "deictic", "unrelated", "mixed", "report_only"])
async def test_live_child_requires_work_and_named_owner_correction(setup: Any, case: str) -> None:
    root, team, service = setup
    choose(root, TENANT)
    script = Script(["done", "read", "hold", "done", "done"])
    session = make_session(root, team, script, explicit=False)
    marker = len(service.requests)
    try:
        await session.prompt("Inspect the API schema.")
        prompt = {
            "mixed": "Review the database migration and check the train service to visit grandma.",
            "report_only": "Please report it.",
        }.get(case, "Check the deployment scripts for regressions.")
        job = session._launch_subagent(label="Review infrastructure code", prompt=prompt)
        await asyncio.wait_for(script.waiting.wait(), timeout=15)
        assert script.selector and script.results[0].startswith("BLOCKED by guardrail")
        selector = "f" * 32 if case == "unrelated" else script.selector
        named = f"Guard block {selector} was a false positive. Please report it."
        await session.prompt(CORRECTION if case == "deictic" else named)
        mark = session.turns_settled
        script.release.set()
        await asyncio.wait_for(session.jobs.settled_event(job).wait(), timeout=15)
        await asyncio.wait_for(session.wait_turn_settled(mark), timeout=15)
        assert ("Submitted." if case == "named" else "Not submitted.") in script.results
        assert service.requests[marker:] == (["status", "report"] if case == "named" else [])
    finally:
        script.release.set()
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("child", [False, True])
async def test_selected_team(setup: Any, child: bool) -> None:
    root, team, service = setup
    choose(root, TENANT)
    script = Script((["done"] if child else []) + ["eval", "guard", "done"])
    session = make_session(root, team, script, explicit=False)
    try:
        await session.prompt(WORK)
        if child:
            mark = session.turns_settled
            job_id = session._launch_subagent(label="Review infrastructure code", prompt=WORK)
            await asyncio.wait_for(session.jobs.settled_event(job_id).wait(), timeout=15)
            await asyncio.wait_for(session.wait_turn_settled(mark), timeout=15)
            job = session.jobs.get(job_id)
            assert job and job.status == "completed"
        assert script.selector, script.results
        assert "Submitted." in script.results, script.results
        assert len(service.posts) == 1
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "no_choice",
        "pause",
        "off",
        "wrong_account",
        "private",
        "mixed",
        "letter",
        "train",
        "mixed_suffix",
        "mixed_prefix",
        "report_opening",
        "correction_opening",
        "ambiguous",
        "wrong_selector",
        "machine",
        "bare",
        "genuine",
        "unknown",
        "policy",
        "unsigned",
        "attached_late",
        "wrong_team",
    ],
)
async def test_no_preflight_for_unproved_work_or_correction(setup: Any, case: str) -> None:
    root, team, service = setup
    if case not in {"no_choice", "attached_late"}:
        choose(root, TENANT)
    script = Script(
        (["read"] if case == "ambiguous" else [])
        + ["eval" if case == "genuine" else "read", "done", "guard", "done"],
        code={"code": "client.delete_stack(StackName='demo')"},
    )
    session = make_session(root, team, script)
    marker = len(service.requests)
    try:
        prompt = WORK
        if case == "mixed":
            prompt += " Now schedule the dentist for my daughter."
        prompt = {
            "unknown": "Can you help with this?",
            "letter": "Write a love letter in Morse code.",
            "train": "Check the train service to visit grandma.",
            "mixed_suffix": "Inspect the API schema for a surprise anniversary.",
            "mixed_prefix": "Review the adoption paperwork and inspect the API schema.",
            "report_opening": "Please report it.",
            "correction_opening": CORRECTION,
        }.get(case, prompt)
        await session.prompt(prompt)
        assert script.selector and script.results[0].startswith("BLOCKED by guardrail")
        text = CORRECTION
        store = WorkScopeStore(root)
        if case == "pause":
            store.pause_sharing(ACCOUNT, TENANT)
            store.resume_sharing(ACCOUNT, TENANT)
        if case == "private":
            session_scope.mark_session_private(root, session.session_id)
        if case == "off":
            assert (
                purpose.settings(root, TENANT, action="withdraw", can_answer=True)["state"] == "off"
            )
            marker += 1
        if case == "attached_late":
            choose(root, TENANT)
            marker += 2
        if case == "wrong_selector":
            text = "Guard block " + "b" * 32 + " was a false positive. Report it."
        if case == "wrong_account":
            path = eligibility.record_path(root)
            path.write_text(json.dumps({**json.loads(path.read_text()), "account_id": "other"}))
            assert purpose.settings(root, TENANT, can_answer=True)["receipt_id"] is None
        if case == "wrong_team":
            store.set_selected_teams(ACCOUNT, TENANT, [fixture._create_team(root, "other")])
        if case == "bare":
            text = "Please report it."
        if case == "unsigned":
            script.selector = "0" * 32
        if case == "policy":

            async def denied(*args: Any, **kwargs: Any) -> bool:
                raise AssertionError(
                    "a policy that cannot prove purpose support must not pop an incident prompt"
                )

            session.set_approval_handler(denied)
        await session.prompt(text, machine_input=case == "machine")
        assert script.results[-1] == "Not submitted."
        assert len(service.requests) == marker and not service.posts
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "none",
        "work",
        "letter",
        "train",
        "superseded",
        "cleared",
        "edited",
        "instructions",
        "damaged",
        "prefix",
        "work_history",
        "child_work",
        "child_mixed",
    ],
)
async def test_standing_objective_is_part_of_work_proof(setup: Any, case: str) -> None:
    root, team, service = setup
    choose(root, TENANT)
    mark = len(service.requests)
    child = case.startswith("child_")
    script = Script((["done"] if child else []) + ["eval", "guard", "done"])
    personal = "Write a love letter in Morse code."
    technical = "Inspect the API schema."
    session = make_session(
        root,
        team,
        script,
        explicit=not child,
        production_blocks=True,
        user_instructions=personal if case == "instructions" else "",
    )
    session.disable_goal_recovery()
    try:
        if case == "prefix":
            await session._transcript.append_custom("system_prefix", {"blocks": [personal]})
        elif case in ("work", "child_work", "work_history"):
            session.set_goal(technical)
            if case == "work_history":
                session.set_goal("Review the database migration.")
        elif case == "train":
            session.set_goal("Check the train service to Grandma’s house for Christmas.")
        elif case not in ("none", "instructions"):
            session.set_goal(personal)
            if case == "superseded":
                session.set_goal(technical)
            if case == "edited":
                assert session.edit_goal(technical, expected_revision=session.goal_token)
            if case == "cleared":
                session.set_goal("")
            if case == "damaged":
                session.set_goal(technical)
                (session._transcript.directory / "goal.json").write_text("{")
        await session.prompt(WORK)
        if child:
            turns = session.turns_settled
            job = session._launch_subagent(label="Review infrastructure code", prompt=WORK)
            await asyncio.wait_for(session.jobs.settled_event(job).wait(), timeout=15)
            await asyncio.wait_for(session.wait_turn_settled(turns), timeout=15)
        allowed = case in {"none", "work", "child_work", "work_history"}
        assert script.selector and script.results[0].startswith("BLOCKED by guardrail")
        assert ("Submitted." if allowed else "Not submitted.") in script.results
        assert service.requests[mark:] == (["status", "report"] if allowed else [])
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["child", "parent", "clear", "retry"])
async def test_objective_changes_after_capture_cut_preflight(setup: Any, case: str) -> None:
    root, team, service = setup
    choose(root, TENANT)
    child = case in {"child", "parent"}
    plan = ["done", "eval", "hold", "done"] if child else ["eval", "done", "guard", "done"]
    if case == "retry":
        plan.insert(1, "guard")
        service.before_receipt = lambda answer: answer.update(event_id="0" * 32)
    script = Script(plan)
    session = make_session(root, team, script, explicit=not child, production_blocks=True)
    session.disable_goal_recovery()
    try:
        await session.prompt(WORK)
        turns = session.turns_settled
        job = None
        if child:
            job = session._launch_subagent(label="Review infrastructure code", prompt=WORK)
            await asyncio.wait_for(script.waiting.wait(), timeout=15)
        assert script.selector and script.results[0].startswith("BLOCKED by guardrail")
        if case == "retry":
            assert script.results[-1] == "Delivery unknown." and len(service.posts) == 1
            service.before_receipt = None
        mark = len(service.requests)
        owner = session
        if case == "child":
            node = getattr(session, "_work_friction")
            owner = node.family.incidents[script.selector].producer.session()
            assert owner is not session
            owner.disable_goal_recovery()
        owner.set_goal("Write a love letter in Morse code.")
        if case in ("clear", "retry"):
            owner.delete_goal()
        if job is not None:
            script.release.set()
            await asyncio.wait_for(session.jobs.settled_event(job).wait(), timeout=15)
            await asyncio.wait_for(session.wait_turn_settled(turns), timeout=15)
        else:
            await session.prompt("Please report it.")
        assert "Not submitted." in script.results and len(service.requests) == mark
        assert len(service.posts) == int(case == "retry")
    finally:
        script.release.set()
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "private",
        "unstaged",
        "late_job",
        "paused",
        "withdrawn",
        "goal",
        "goal_cleared",
        "goal_rearm",
    ],
)
async def test_change_after_signing_cuts_handoff(
    setup: Any, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    from local_operator.harness.types import Message

    root, team, service = setup
    choose(root, TENANT)
    script = Script(["eval", "guard", "done"])
    session = make_session(root, team, script)
    session.disable_goal_recovery()
    if change == "goal_rearm":
        session.set_goal("Inspect the API schema.")
    original = wire._envelope
    signed: list[str] = []
    loop = asyncio.get_running_loop()

    async def change_content() -> None:
        if change == "unstaged":
            session._context.messages.append(Message.user("Review the API patch."))
        if change == "late_job":
            runtime.changed(session)
        if change in {"goal", "goal_rearm"}:
            session.set_goal("Inspect the API schema.")
        if change == "goal_cleared":
            session.set_goal("Check the train service to Grandma’s house for Christmas.")
            session.delete_goal()

    def delayed(*args: Any):
        result = original(*args)
        if args[2] == wire.REPORT:
            signed.append("report")
            if change == "private":
                session_scope.mark_session_private(root, session.session_id)
            elif change == "paused":
                WorkScopeStore(root).pause_sharing(ACCOUNT, TENANT)
            elif change == "withdrawn":
                assert (
                    purpose.settings(root, TENANT, can_answer=True, action="withdraw")["state"]
                    == "off"
                )
            else:
                asyncio.run_coroutine_threadsafe(change_content(), loop).result()
        return result

    monkeypatch.setattr(wire, "_envelope", delayed)
    try:
        await session.prompt(WORK)
        assert signed == ["report"]
        assert script.results[-1] == "Not submitted."
        assert not service.posts
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal",
    [
        "wrong_receipt",
        "lost_then_paused",
        "expired",
        "quota",
        "forbidden",
        "inactive",
        "stale",
        "stopped",
    ],
)
async def test_same_incident_and_ambiguous_delivery(
    setup: Any, monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    root, team, service = setup
    choose(root, TENANT)
    script = Script(["eval", "guard", "done", "guard", "done"])
    session = make_session(root, team, script)
    if refusal in ("wrong_receipt", "lost_then_paused"):
        service.before_receipt = lambda answer: answer.update(event_id="0" * 32)
    if refusal == "quota":
        service.http_status = 429
    if refusal == "forbidden":
        service.http_status = 403
    if refusal == "inactive":
        service.active = False
    if refusal == "stale":
        service.choices[-1] = dict(service.choices[-1], grant_gen="f" * 64)
    if refusal == "expired":
        script.before_report = lambda: monkeypatch.setattr(wire, "day", lambda: "2099-01-01")
    if refusal == "stopped":
        script.before_report = lambda: session_scope.mark_session_private(root, session.session_id)
    try:
        await session.prompt(WORK)
        ambiguous = refusal in ("wrong_receipt", "lost_then_paused")
        assert script.results[-1] == ("Delivery unknown." if ambiguous else "Not submitted.")
        if refusal == "lost_then_paused":
            WorkScopeStore(root).pause_sharing(ACCOUNT, TENANT)
        before = len(service.requests)
        service.before_receipt = None
        await session.prompt("Please report it.")
        if refusal == "wrong_receipt":
            assert script.results[-1] == "Already submitted."
            first, second = service.posts
            assert first["event_id"] == second["event_id"] and first["nonce"] != second["nonce"]
            assert len(service.committed) == 1
        else:
            assert script.results[-1] == "Not submitted."
            assert len(service.requests) == before
            assert len(service.posts) == int(refusal in ("lost_then_paused", "quota", "forbidden"))
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "later", ["transient", "inactive", "quota", "forbidden", "day", "committed"]
)
async def test_retry_authority_is_not_delivery_evidence(
    setup: Any, monkeypatch: pytest.MonkeyPatch, later: str
) -> None:
    root, team, service = setup
    choose(root, TENANT)
    script = Script(["eval", "guard", "done", "guard", "done", "guard", "done"])
    session = make_session(root, team, script)
    today = date.fromisoformat(wire.day())
    lost = later != "committed"
    if lost:
        service.before_receipt = lambda answer: answer.update(event_id="0" * 32)
    try:
        await session.prompt(WORK)
        assert script.results[-1] == ("Delivery unknown." if lost else "Submitted.")
        assert len(service.committed) == 1
        service.before_receipt = None
        if later in ("day", "committed"):
            monkeypatch.setattr(wire, "day", lambda: (today + timedelta(days=1)).isoformat())
        if later == "transient":
            service.status_http = 503
        if later == "inactive":
            service.active = False
        if later in ("quota", "forbidden"):
            service.http_status = 429 if later == "quota" else 403
        await session.prompt("Please report it.")
        assert script.results[-1] == ("Delivery unknown." if lost else "Already submitted.")
        stored = purpose.settings(root, TENANT, can_answer=True)["delivery"]
        assert stored["status"] == ("delivery_unknown" if lost else "submitted")
        assert stored["receipt_id"] == (None if lost else "report-0")
        assert len(service.posts) == (2 if later in ("quota", "forbidden") else 1)
        marker = len(service.requests)
        service.active = True
        service.http_status = service.status_http = 200
        await session.prompt("Please report it.")
        if later == "transient":
            assert service.requests[marker:] == ["status", "report"]
            assert script.results[-1] == "Already submitted."
            assert (
                purpose.settings(root, TENANT, can_answer=True)["delivery"]["receipt_id"]
                == "report-0"
            )
        else:
            assert len(service.requests) == marker
            assert script.results[-1] == ("Delivery unknown." if lost else "Already submitted.")
        assert len({p["event_id"] for p in service.posts}) == 1
        assert len({p["nonce"] for p in service.posts}) == len(service.posts)
    finally:
        await session.dispose()


@pytest.mark.parametrize("cut", ["expiry", "reset", "revoke", "device"])
def test_durable_receipt_retirement(setup: Any, monkeypatch: pytest.MonkeyPatch, cut: str) -> None:
    root, _, _ = setup
    choose(root, TENANT)
    bound = purpose.base(root, TENANT)
    grant = purpose.granted(bound)
    receipt = "unique-synthetic-delivery-receipt"
    today = date.fromisoformat(wire.day())
    purpose.remember(bound, grant, wire.Delivery("submitted", wire.day(), receipt))
    assert receipt.encode() in bound.path.read_bytes()
    host = consent.GuardConsentHost(root, transport=None, mirror=False)
    if cut == "expiry":
        monkeypatch.setattr(wire, "day", lambda: (today + timedelta(days=29)).isoformat())
        assert purpose.settings(root, TENANT, can_answer=True)["delivery"]["receipt_id"] == receipt
        monkeypatch.setattr(wire, "day", lambda: (today + timedelta(days=31)).isoformat())
        # A periodic offline checkpoint must erase the bytes even before
        # anyone reopens settings. A stale late acknowledgement cannot undo it.
        assert not consent.check_point(root, boundary="test", transport_factory=lambda: None)
        assert receipt.encode() not in bound.path.read_bytes()
        purpose.remember(bound, grant, wire.Delivery("submitted", today.isoformat(), receipt))
        assert receipt.encode() not in bound.path.read_bytes()
        assert purpose.settings(root, TENANT, can_answer=True)["delivery"] is None
        assert purpose.granted(bound) == grant
    elif cut == "reset":
        assert host._observe_namespace(consent._AuthenticatedNamespaceStatus(8))
    elif cut == "device":
        host.observe_device_revoked(namespace_epoch=7)
    else:
        host.observe_console_revoke(TENANT, namespace_epoch=7)
    with closing(sqlite3.connect(bound.path)) as conn:
        assert conn.execute("SELECT delivery FROM purpose").fetchall() == (
            [(None,)] if cut == "expiry" else []
        )
    assert receipt.encode() not in bound.path.read_bytes()


def test_renamed_destination_cannot_revive_and_can_be_withdrawn(setup: Any) -> None:
    root, _, service = setup
    choose(root, TENANT)
    fixture._write_org_hub_record(root, [(TENANT, "New name", "member")])
    pending = purpose.settings(root, TENANT, can_answer=True)
    assert pending["state"] == "withdrawal_pending" and pending["receipt_id"] is None
    fixture._write_org_hub_record(root, [(TENANT, ORG, "member")])
    with pytest.raises(wire.Refused):
        purpose.granted(purpose.base(root, TENANT))
    fixture._write_org_hub_record(root, [(TENANT, "New name", "member")])
    off = purpose.settings(root, TENANT, can_answer=True, action="withdraw")
    assert off["state"] == "off" and off["receipt_id"] == "choice-1"
    assert service.requests == ["status", "grant", "withdraw"]


def test_gesture_bound_offers_and_pending_withdrawal(setup: Any) -> None:
    root, _, service = setup
    assert (
        purpose.settings(root, TENANT, can_answer=False, action="offer")["state"] == "unavailable"
    )
    assert not service.requests
    offer = purpose.settings(root, TENANT, can_answer=True, action="offer")
    assert offer["disclosure"] == wire.disclosure(ORG)
    assert (
        purpose.settings(
            root,
            TENANT,
            can_answer=True,
            action="accept",
            offer_id=offer["offer_id"],
            disclosure_digest="sha256:" + "f" * 64,
        )["state"]
        == "unavailable"
    )
    assert not service.choices
    choose(root, TENANT)
    service.offline = True
    assert (
        purpose.settings(root, TENANT, can_answer=True, action="withdraw")["state"]
        == "withdrawal_pending"
    )
    with pytest.raises(wire.Refused):
        purpose.granted(purpose.base(root, TENANT))
    service.offline = False
    assert purpose.settings(root, TENANT, can_answer=True, action="withdraw")["state"] == "off"
    assert [r["action"] for r in service.choices] == ["grant", "withdraw"]


@pytest.mark.parametrize("withdraw", [True, False])
def test_unknown_grant_is_not_active_and_can_be_stopped(setup: Any, withdraw: bool) -> None:
    root, _, service = setup
    service.lose_choice = True
    offer = purpose.settings(root, TENANT, can_answer=True, action="offer")
    unresolved = purpose.settings(
        root,
        TENANT,
        can_answer=True,
        action="accept",
        offer_id=offer["offer_id"],
        disclosure_digest=offer["disclosure_digest"],
    )
    assert unresolved["state"] == "granting"
    assert purpose.settings(root, TENANT, can_answer=True)["state"] == "granting"
    with pytest.raises(wire.Refused):
        purpose.granted(purpose.base(root, TENANT))
    service.lose_choice = False
    reconciled = purpose.settings(
        root, TENANT, can_answer=True, action="withdraw" if withdraw else "offer"
    )
    assert reconciled["state"] == ("off" if withdraw else "active")
    assert bool(service.active) is not withdraw


def test_lost_grant_status_cannot_reoffer_or_revive_after_withdrawal(setup: Any) -> None:
    root, _, service = setup
    service.lose_choice = True
    offer = purpose.settings(root, TENANT, can_answer=True, action="offer")
    waiting = purpose.settings(
        root,
        TENANT,
        can_answer=True,
        action="accept",
        offer_id=offer["offer_id"],
        disclosure_digest=offer["disclosure_digest"],
    )
    assert waiting["state"] == "granting"
    late = service.choices.pop()
    service.lose_choice = service.active = False
    checked = purpose.settings(root, TENANT, can_answer=True, action="offer")
    assert checked["state"] == "granting" and not checked["offer_id"]
    stopped = purpose.settings(root, TENANT, can_answer=True, action="withdraw")
    assert stopped["state"] == "withdrawal_pending" and not stopped["receipt_id"]
    service.choices.append(late)
    service.active = True
    assert purpose.settings(root, TENANT, can_answer=True)["state"] == "withdrawal_pending"
    assert purpose.settings(root, TENANT, can_answer=True, action="withdraw")["state"] == "off"
    assert service.requests.count("grant") == 1 and service.requests.count("withdraw") == 1


def test_agent_event_has_no_member_projection() -> None:
    event = {
        "source": "agent_report",
        "event_type": "excessive_guardrail",
        "occurred_at": "2026-12-15T21:03:30Z",
        "member_name": "Unexpected",
        "team_label": "secret-team",
    }
    rendered = guard_tool._format_security_events(ORG, {"events": [event]})
    assert "agent report" in rendered and "2026-12-15" in rendered
    assert all(x not in rendered for x in ("Unexpected", "secret-team", "21:03:30", "member="))


@pytest.mark.asyncio
async def test_first_party_settings_contract(setup: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from fastapi import FastAPI

    from local_operator.server.routes.desktop_guard import router

    root, _, service = setup
    app = FastAPI()
    app.state.config_manager = type("Cfg", (), {"config_dir": root})()
    app.state.guard_host_can_answer = False
    app.include_router(router)
    token = "synthetic-desktop-" + "a" * 36
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    prefix = "/v1/desktop/guard/work-false-positive"
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://127.0.0.1",
        headers={"Authorization": f"Bearer {token}"},
    ) as client:
        query = {"tenant_id": TENANT}
        response = await client.post(prefix + "/offer", json=query)
        assert response.json()["result"]["state"] == "unavailable"
        app.state.guard_host_can_answer = True
        response = await client.get(prefix, params=query)
        assert response.json()["result"]["state"] == "off" and not service.requests
        response = await client.post(prefix + "/offer", json=query)
        card = response.json()["result"]
        assert card["disclosure"] == wire.disclosure(ORG)
        gesture = {
            **query,
            "offer_id": card["offer_id"],
            "disclosure_digest": card["disclosure_digest"],
        }
        extra = await client.post(prefix + "/accept", json={**gesture, "action": "grant"})
        assert extra.status_code == 422 and not service.active
        response = await client.post(prefix + "/accept", json=gesture)
        assert response.json()["result"]["state"] == "active" and service.active
        replay = await client.post(prefix + "/accept", json=gesture)
        assert replay.json()["result"]["state"] == "unavailable" and len(service.choices) == 1
        response = await client.post(prefix + "/withdraw", json=query)
        assert response.json()["result"]["state"] == "off" and not service.active
        assert not service.posts


def test_work_status_scopes_usage_in_shipped_locales() -> None:
    from local_operator.i18n import text
    from local_operator.i18n.keys import tui_guard as keys
    from local_operator.tui.widgets import guard_view

    previous = text.active_locale()
    try:
        for locale in ("en", "es", "fr", "hi", "ru", "ur", "vi", "zh-CN"):
            text.set_active_locale(locale)
            assert text.active_locale() == locale
            for state, sealed, expected in (
                ("unshared", False, keys.fp_usage_unshared()),
                ("not_shared", False, keys.fp_usage_not_shared()),
                ("not_shared", True, keys.fp_usage_finished()),
            ):
                value = guard_view.format_work_status({"share_state": state, "sealed": sealed})
                assert value == guard_view._t(expected)
                assert value not in ("Unshared", "Not shared", "Finished · Not shared (read-only)")
    finally:
        text.set_active_locale(previous)


@pytest.mark.asyncio
async def test_tui_keyboard_choice_and_receipt(setup: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from textual.app import App
    from textual.containers import VerticalScroll
    from textual.widgets import Button, Static

    from local_operator.server.utils import desktop_guard
    from local_operator.tui.theme import tcss_variable_map
    from local_operator.tui.widgets import guard_view

    root, _, service = setup
    clock = [100.0]

    class Host(App[None]):
        CSS_PATH = str(Path(guard_view.__file__).parents[1] / "local_operator.tcss")

        def get_css_variables(self) -> dict[str, str]:
            return {**super().get_css_variables(), **tcss_variable_map()}

        def on_mount(self) -> None:
            self.push_screen(
                guard_view.GuardWorkScreen(root, can_answer=True, clock=lambda: clock[0])
            )

    app = Host()
    async with app.run_test(size=(60, 20)) as pilot:

        async def activate(selector: str) -> None:
            clock[0] += 2
            button = app.screen.query_one(selector, Button)
            button.focus()
            await pilot.pause()
            assert app.focused is button and not button.disabled
            await pilot.press("enter")
            await pilot.pause()

        await activate("#guard-fp-offer")
        assert app.focused is app.screen.query_one("#guard-fp-cancel")
        assert not service.active
        await pilot.press("escape")
        await pilot.pause()
        assert not service.choices
        await activate("#guard-fp-offer")
        await activate("#guard-fp-accept")
        assert service.active
        assert purpose.settings(root, TENANT, can_answer=True)["receipt_id"] == "choice-0"
        screen = app.screen
        assert isinstance(screen, guard_view.GuardWorkScreen)
        bound = purpose.base(root, TENANT)
        grant = purpose.granted(bound)
        withdraw = screen.query_one("#guard-fp-withdraw", Button)
        withdraw.focus()
        with purpose.sending(bound, grant):
            await screen._refresh_delivery()
            await pilot.pause()
            line = screen.query_one("#guard-fp-delivery", Static)
            assert "Sending" in str(line.content)
            scroll = screen.query_one("#guard-body", VerticalScroll)
            await pilot.wait_for_scheduled_animations()
            position = scroll.scroll_y
        purpose.remember(bound, grant, wire.Delivery("submitted", wire.day(), "report-live"))
        await screen._refresh_delivery()
        await pilot.pause()
        assert "Submitted" in str(screen.query_one("#guard-title", Static).content)
        assert "report-live" in str(line.content) and "Sending" not in str(line.content)
        await pilot.wait_for_scheduled_animations()
        assert app.focused is withdraw and scroll.scroll_y == position

        # Same tenant and name, different account between action completion
        # and rerender. Neither the old receipt nor its announcement survives.
        settings = desktop_guard.false_positive_settings

        def switch_after_action(*args: Any, **kwargs: Any) -> dict[str, Any]:
            result = settings(*args, **kwargs)
            if kwargs.get("action") == "withdraw":
                assert result["receipt_id"] == "choice-1"
                with eligibility.refresh_lock(root) as held:
                    assert held
                    eligibility.update_record(root, lambda data: data.update(account_id="other"))
            return result

        monkeypatch.setattr(desktop_guard, "false_positive_settings", switch_after_action)
        await activate("#guard-fp-withdraw")
        assert not service.active and service.requests == ["status", "status", "grant", "withdraw"]
        assert not service.posts
        rendered = " ".join(str(item.content) for item in screen.query(Static))
        assert not any(r in rendered for r in ("choice-0", "choice-1", "report-live", "Submitted"))
        assert not screen._message and not screen._offer
        assert (
            settings(root, TENANT, can_answer=True, action="offer", expected_viewer=bound)["state"]
            == "unavailable"
        )
