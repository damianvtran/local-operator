"""The ``integrations`` tool over a faked agent-server (RFC Team Integrations §8, Phase 3a).

The HTTP layer is faked at the Team Bridge client's ``_authorized`` seam, so the
real ``IntegrationsClient`` runs: its refusal mapping, the house envelope parse
and the 204 path. The fake server models the parts of agent-server PR #401 the
harness relies on — a draft answers a publish commitment, ``prepare: true``
answers one for a post-publish action, every commitment is single use
(``409 commitment_already_used`` on replay), and a mint answers the raw secret
exactly once. The ask queue and the secret store are the REAL ones under a
sandboxed config dir, so "sealed", "refused" and "nothing leaked" are read back
from the same objects production uses.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets as pysecrets
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.asks.queue import AskQueue
from local_operator.harness.types import ToolContext, ToolResult
from local_operator.paths import CONFIG_DIR_ENV
from local_operator.secrets.crypto import generate_master_key
from local_operator.secrets.store import SecretStore
from local_operator.team_bridge import integrations as integ
from local_operator.team_bridge.integration_consent import IntegrationConsent
from local_operator.tools import integrations_tool
from local_operator.tools.integrations_tool import (
    build_integrations_tool,
    execute_integrations,
)

TENANT = "ten_acme"
APP = "iap_" + "a" * 32
CHANNEL = "bcv_" + "c" * 32
CHANNEL_CANARY = "bcv_" + "d" * 32
HOOK = "ihk_" + "3" * 32
AGENT_A = "bep_" + "1" * 32
AGENT_B = "bep_" + "2" * 32
BASE = 1_700_000_000_000


# ---------------------------------------------------------------------------
# the fake agent-server
# ---------------------------------------------------------------------------


class FakeServer:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        self.commitments: dict[str, dict[str, Any]] = {}
        self.minted: list[str] = []
        self.app_status = "draft"
        self.app_scopes: list[str] = ["chat:write"]
        self.app_revision = 1
        self.channels: list[dict[str, Any]] = [
            {"id": CHANNEL, "name": "alerts-prod", "installed_app_ids": []}
        ]
        self.installations: list[dict[str, Any]] = []
        self.tokens: list[dict[str, Any]] = []
        self.hooks: list[dict[str, Any]] = []
        self.draft_credential: dict[str, Any] = {"kind": "token"}
        self.refuse: tuple[int, dict[str, Any]] | None = None
        self.dark = False

    def _commit(self, action: str) -> dict[str, Any]:
        digest = pysecrets.token_hex(32)
        self.commitments[digest] = {"action": action, "used": False}
        return {
            "action": action,
            "confirmation_commitment": digest,
            "expires_at": "2026-11-18T12:15:00Z",
            "revision": self.app_revision,
        }

    def _consume(self, body: dict[str, Any], action: str) -> tuple[int, dict[str, Any]] | None:
        c = self.commitments.get(str(body.get("confirmation_commitment") or ""))
        if not body.get("ask_ref"):
            return 403, {
                "error": "A confirmation commitment is required.",
                "code": "commitment_required",
            }
        if c is None or c["used"]:
            return 409, {
                "error": "This confirmation commitment has already been used or expired.",
                "code": "commitment_already_used",
            }
        if c["action"] != action:
            return 409, {"error": "mismatch", "code": "commitment_mismatch"}
        c["used"] = True
        return None

    def _secret(self, prefix: str) -> str:
        value = prefix + pysecrets.token_urlsafe(32).replace("-", "x").replace("_", "y") + "_Ab12Cd"
        self.minted.append(value)
        return value

    def handle(self, method: str, path: str, body: dict[str, Any] | None) -> tuple[int, Any]:
        self.calls.append((method, path, body))
        if path == "/messaging/status":
            return 200, {
                "tenants": [{"tenant_id": TENANT, "tenant_name": "Acme", "eligible": True}]
            }
        if self.dark:
            # Echo's router 404 for an unregistered route: no integration code.
            return 404, {"error": "Not Found", "code": "not_found_route_x"}
        if self.refuse is not None:
            return self.refuse
        root = f"/tenants/{TENANT}/integrations"
        body = body or {}
        if path == f"{root}/channels":
            return 200, {
                "channels": list(self.channels),
                "can_manage_integrations": True,
            }
        if path == f"{root}/apps" and method == "GET":
            return 200, {"apps": [], "app_summaries": [], "visibility": "full"}
        if path == f"{root}/apps" and method == "POST":
            self.draft_credential = dict(body.get("initial_credential") or {"kind": "none"})
            self.app_scopes = list(body["scopes"])
            return 201, {
                "app": {
                    "id": APP,
                    "name": body["name"],
                    "status": "draft",
                    "revision": self.app_revision,
                    "scopes": body["scopes"],
                },
                "commitment": self._commit("publish"),
            }
        if path == f"{root}/apps/{APP}" and method == "PATCH":
            self.app_revision += 1
            payload = {
                "app": {
                    "id": APP,
                    "name": body.get("name", "Alertmanager"),
                    "description": body.get("description", "Prod alert ingestion"),
                    "status": self.app_status,
                    "revision": self.app_revision,
                    "initial_credential": self.draft_credential,
                }
            }
            if self.app_status == "draft":
                payload["commitment"] = self._commit("publish")
            return 200, payload
        if path == f"{root}/apps/{APP}" and method == "GET":
            return 200, {
                "visibility": "full",
                "app": {
                    "id": APP,
                    "name": "Alertmanager",
                    "description": "Prod alert ingestion",
                    "status": self.app_status,
                    "revision": self.app_revision,
                    "scopes": list(self.app_scopes),
                    "proposed_channel_ids": [CHANNEL],
                    "initial_credential": dict(self.draft_credential),
                },
                "installations": list(self.installations),
                "tokens": list(self.tokens),
                "hooks": [dict(h) for h in self.hooks],
            }
        if path == f"{root}/apps/{APP}/publish":
            if body.get("prepare"):
                return 200, {"prepared": True, "commitment": self._commit("publish")}
            refused = self._consume(body, "publish")
            if refused:
                return refused
            self.app_status = "active"
            if self.draft_credential.get("kind") == "hook":
                created = {
                    "id": HOOK,
                    "name": self.draft_credential.get("name", "Alertmanager"),
                    "vendor": self.draft_credential.get("vendor", "alertmanager"),
                    "status": "off",
                    "revision": 1,
                    "routes": list(self.draft_credential.get("destinations") or []),
                }
                self.hooks = [created]
                self.installations = [{"id": "ins_1", "conversation_id": CHANNEL}]
                return 200, {
                    "app": {"id": APP, "name": "Alertmanager", "status": "active"},
                    "installations": [{"conversation_id": CHANNEL}],
                    "hook": dict(created),
                    "secret": self._secret("rdi_hk_"),
                }
            return 200, {
                "app": {"id": APP, "name": "Alertmanager", "status": "active"},
                "installations": [{"conversation_id": CHANNEL}],
                "token": {
                    "id": "itk_" + "1" * 32,
                    "prefix_hint": "AbCdEf",
                    "scopes": ["chat:write"],
                },
                "secret": self._secret("rdi_at_"),
            }
        if path == f"{root}/apps/{APP}/tokens":
            if body.get("prepare"):
                return 200, {"prepared": True, "commitment": self._commit("mint_token")}
            refused = self._consume(body, "mint_token")
            if refused:
                return refused
            return 201, {
                "token": {
                    "id": "itk_" + "2" * 32,
                    "prefix_hint": "ZyXwVu",
                    "scopes": body.get("scopes"),
                },
                "secret": self._secret("rdi_at_"),
            }
        if path == f"{root}/apps/{APP}/hooks" and method == "POST":
            if body.get("prepare"):
                return 200, {"prepared": True, "commitment": self._commit("create_hook")}
            refused = self._consume(body, "create_hook")
            if refused:
                return refused
            created = {
                "id": HOOK,
                "name": body.get("name", "Alerts"),
                "vendor": body["vendor"],
                "status": "off",
                "revision": 1,
                "routes": list(body.get("destinations") or []),
            }
            self.hooks.append(created)
            return 201, {
                "hook": dict(created),
                "ingest_path": f"/v1/integrations/hooks/{HOOK}",
                "secret": self._secret("rdi_hk_"),
            }
        if method == "PATCH" and path.startswith(f"{root}/apps/{APP}/hooks/"):
            hook_id = path.rsplit("/", 1)[-1]
            hook = next((h for h in self.hooks if h.get("id") == hook_id), None)
            if hook is None:
                return 404, {
                    "error": "The integration resource was not found.",
                    "code": "not_found",
                }
            if body.get("status") == "on":
                if body.get("prepare"):
                    return 200, {"prepared": True, "commitment": self._commit("patch_hook")}
                refused = self._consume(body, "patch_hook")
                if refused:
                    return refused
                hook["status"] = "on"
                hook["revision"] = int(hook.get("revision") or 1) + 1
                return 200, {"hook": dict(hook)}
            if body.get("status") == "off":
                hook["status"] = "off"
                hook["revision"] = int(hook.get("revision") or 1) + 1
                return 200, {"hook": dict(hook)}
            return 400, {"error": "unsupported hook patch", "code": "invalid_request"}
        if path == f"{root}/apps/{APP}/installations":
            if body.get("prepare"):
                return 200, {"prepared": True, "commitment": self._commit("install")}
            refused = self._consume(body, "install")
            if refused:
                return refused
            return 201, {"installation": {"conversation_id": body["conversation_id"]}}
        if method == "PATCH" and path.startswith(f"{root}/apps/{APP}/installations/"):
            conv_id = path.rsplit("/", 1)[-1]
            inst = next(
                (row for row in self.installations if row.get("conversation_id") == conv_id),
                None,
            )
            if inst is None:
                return 404, {
                    "error": "The integration resource was not found.",
                    "code": "not_found",
                }
            ranks = {"none": 0, "sev1": 1, "sev2": 2, "": 2, "sev3": 3, "sev4": 4}
            cur_wake = str(inst.get("wake_min_severity") or "") or "sev2"
            next_wake = str(body["wake_min_severity"]) if "wake_min_severity" in body else cur_wake
            if next_wake not in ("none", "sev1", "sev2", "sev3", "sev4"):
                return 400, {"error": "unknown wake_min_severity", "code": "invalid_request"}
            cur_mentions = sorted({str(m) for m in (inst.get("configured_mentions") or ()) if m})
            next_mentions = (
                sorted({str(m) for m in body["configured_mentions"] if m})
                if "configured_mentions" in body
                else cur_mentions
            )
            cur_runbooks = bool(inst.get("allow_deterministic_runbooks"))
            next_runbooks = (
                bool(body["allow_deterministic_runbooks"])
                if "allow_deterministic_runbooks" in body
                else cur_runbooks
            )
            widens = (
                ranks[next_wake] > ranks[cur_wake]
                or (next_runbooks and not cur_runbooks)
                or bool(set(next_mentions) - set(cur_mentions))
            )
            narrows = (not widens) and (
                ranks[next_wake] < ranks[cur_wake]
                or (not next_runbooks and cur_runbooks)
                or bool(set(cur_mentions) - set(next_mentions))
            )
            if widens:
                if body.get("prepare"):
                    return 200, {
                        "prepared": True,
                        "commitment": self._commit("patch_installation"),
                    }
                refused = self._consume(body, "patch_installation")
                if refused:
                    return refused
            elif body.get("prepare"):
                return 400, {"error": "nothing to prepare", "code": "invalid_request"}
            elif body.get("confirmation_commitment"):
                return 409, {
                    "error": "This confirmation commitment has already been used or expired.",
                    "code": "commitment_already_used",
                }
            if widens or narrows:
                inst["wake_min_severity"] = next_wake
                inst["configured_mentions"] = list(next_mentions)
                inst["allow_deterministic_runbooks"] = next_runbooks
                self.app_revision += 1
            return 200, {"installation": dict(inst)}
        if method == "DELETE" and path.startswith(f"{root}/apps/{APP}/tokens/"):
            return 204, None
        return 404, {"error": "The integration resource was not found.", "code": "not_found"}


class FakeBridge:
    """Stands in for ``TeamBridgeClient``: only ``_authorized`` is reached."""

    def __init__(self, server: FakeServer) -> None:
        self.server = server

    async def _authorized(
        self, method: str, path: str, *, body=None, params=None, **_: Any
    ) -> httpx.Response:
        status, payload = self.server.handle(method, path, dict(body) if body is not None else None)
        request = httpx.Request(method, "https://api.example.test/v1" + path)
        if payload is None:
            return httpx.Response(status, request=request)
        content = payload if status >= 400 else {"msg": "ok", "result": payload}
        return httpx.Response(status, json=content, request=request)


# ---------------------------------------------------------------------------
# the harness side: a real queue, a real store, a session-shaped seam
# ---------------------------------------------------------------------------


class _Session:
    def credential_names(self) -> list[str]:
        return []

    def ask_reach(self) -> list[str]:
        return ["tui"]

    def _spawn_background(self, coro):
        coro.close()

    async def deliver_ask_messages(self, messages) -> None:
        return None


class Rig:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        root = tmp_path / "config"
        root.mkdir()
        (tmp_path / "home").mkdir()
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv(CONFIG_DIR_ENV, str(root))
        self.store = SecretStore(generate_master_key(), base=root)
        self.store.initialize()
        assert self.store.path.is_relative_to(root), "store escaped the sandbox"
        import local_operator.secrets.access as access

        monkeypatch.setattr(access, "open_store", lambda base=None, create=False: self.store)
        self.now = [BASE]
        self.queue = AskQueue(
            _Session(), config_dir=root, session_id="s1", clock=lambda: self.now[0]
        )
        self.answered: set[str] = set()
        self.seam = IntegrationConsent(
            lambda: self.queue, lambda: set(self.answered), session_id="s1"
        )
        self.server = FakeServer()
        self.client = integ.IntegrationsClient(FakeBridge(self.server))  # type: ignore[arg-type]
        self.results: list[Any] = []

    def context(self, **overrides: Any) -> ToolContext:
        fields: dict[str, Any] = {
            "ask_user": lambda *a, **k: None,
            "integration_consent": self.seam,
            "integrations_client_factory": lambda: self.client,
            "session_id": "s1",
        }
        fields.update(overrides)
        return ToolContext(**fields)

    def call(self, **args: Any) -> dict[str, Any]:
        async def invoke() -> ToolResult:
            # The guard exposes an Awaitable; Python 3.11's asyncio.run requires
            # a coroutine, so await the public tool boundary inside one.
            return await execute_integrations("call-1", args, None, None, self.context())

        result = asyncio.run(invoke())
        self.results.append(result)
        return dict(result.details or {})

    def answer(self, ask_id: str, pick: str, *, person: bool = True) -> None:
        receipt = self.queue.respond(ask_id, {integ.QUESTION_ID: [pick]}, by="user")
        assert receipt.get("ok"), receipt
        if person:
            # What Session._run_answered_ask_ids holds once the person's
            # answer row is classified (ask_answer_is_person).
            self.answered.add(ask_id)

    def consent(self, ask_id: str) -> dict[str, Any]:
        record = self.queue.find(ask_id)
        assert record is not None
        return dict(record["consent"])

    def mutating_calls(self) -> list[tuple[str, str, dict[str, Any] | None]]:
        return [c for c in self.server.calls if c[0] != "GET" and not (c[2] or {}).get("prepare")]

    def transcript_text(self) -> str:
        return "\n".join(
            json.dumps([getattr(c, "text", "") for c in r.content])
            + json.dumps(r.details or {}, default=str)
            for r in self.results
        )


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    return Rig(tmp_path, monkeypatch)


def _draft(rig: Rig, **extra: Any) -> dict[str, Any]:
    args = {
        "op": "draft_app",
        "name": "Alertmanager",
        "scopes": ["chat:write"],
        "channel_ids": [CHANNEL],
        "credential": "token",
        "secret_name": "RADIENT_APP_AM_TOKEN",
    }
    args.update(extra)
    return rig.call(**args)


# ---------------------------------------------------------------------------
# the happy path, and the zero-plaintext guarantee
# ---------------------------------------------------------------------------


def test_draft_files_one_human_ask_and_creates_nothing_live(rig: Rig) -> None:
    out = _draft(rig)
    assert out["state"] == "queued" and out["app_id"] == APP
    consent = rig.consent(out["ask_id"])
    draft_commitment = [b for (_, p, b) in rig.server.calls if p.endswith("/apps") and b]
    assert consent["op"] == integ.CONSENT_OP
    assert (
        consent["integration_op"] == "publish_app"
        and consent["secret_name"] == "RADIENT_APP_AM_TOKEN"
    )
    # The frozen commitment is the one the server answered the draft with.
    assert consent["commitment"] in rig.server.commitments
    assert rig.server.commitments[consent["commitment"]]["action"] == "publish"
    assert draft_commitment and rig.mutating_calls() == [
        ("POST", f"/tenants/{TENANT}/integrations/apps", draft_commitment[0])
    ]
    record = rig.queue.find(out["ask_id"])
    assert record is not None and record["status"] == "open"
    question = record["questions"][0]
    assert "Alertmanager" in question["question"] and "#alerts-prod" in question["question"]
    assert "RADIENT_APP_AM_TOKEN" in question["question"]
    assert [o["label"] for o in question["options"]] == ["Cancel", "Approve and publish"]
    assert question.get("recommended") is None


def test_publish_before_an_answer_reuses_the_queued_ask_and_calls_nothing(rig: Rig) -> None:
    out = _draft(rig)
    before = list(rig.server.calls)
    again = rig.call(op="publish_app", app_id=APP)
    assert again["state"] == "queued" and again["ask_id"] == out["ask_id"]
    assert [c for c in rig.server.calls[len(before) :] if c[1] != "/messaging/status"] == []


def test_approved_publish_seals_the_token_and_never_leaks_it(
    rig: Rig, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    out = _draft(rig)
    frozen = rig.consent(out["ask_id"])["commitment"]
    rig.answer(out["ask_id"], "Approve and publish")
    done = rig.call(op="publish_app", app_id=APP)
    assert done["state"] == "done", done
    # The server received exactly the frozen commitment and an ask_ref naming the ask.
    publish = [
        b
        for (m, p, b) in rig.server.calls
        if p.endswith("/publish") and not (b or {}).get("prepare")
    ]
    assert publish == [{"confirmation_commitment": frozen, "ask_ref": f"lop:s1:{out['ask_id']}"}]
    (raw,) = rig.server.minted
    assert raw.startswith("rdi_at_")
    # Sealed: the store holds the exact bytes under the frozen name.
    assert rig.store.get("RADIENT_APP_AM_TOKEN") == raw.encode()
    from local_operator.secrets import runtime

    assert raw in runtime.registered_values()
    meta = done["credential"]
    assert (
        meta["secret_name"] == "RADIENT_APP_AM_TOKEN"
        and meta["length"] == len(raw)
        and meta["sealed"]
    )
    # ZERO secret bytes in the tool result (text and details) or in any log record.
    assert raw not in rig.transcript_text()
    assert raw[7:] not in rig.transcript_text()
    assert raw not in caplog.text and raw[7:] not in caplog.text
    # The grant is spent: a repeat cannot publish twice.
    again = rig.call(op="publish_app", app_id=APP)
    assert again["state"] != "done"


def test_mint_token_two_step_seals_and_preflights_the_name(rig: Rig) -> None:
    rig.server.app_status = "active"
    args = {
        "op": "mint_token",
        "app_id": APP,
        "scopes": ["chat:write", "chat:write.thread"],
        "secret_name": "SCRAPER_TOKEN",
    }
    first = rig.call(**args)
    assert first["state"] == "queued"
    assert rig.server.minted == []
    rig.answer(first["ask_id"], "Approve")
    done = rig.call(**args)
    assert done["state"] == "done" and done["token"]["prefix_hint"] == "ZyXwVu"
    assert rig.store.get("SCRAPER_TOKEN") == rig.server.minted[0].encode()
    assert rig.server.minted[0] not in rig.transcript_text()


def test_a_taken_secret_name_is_refused_before_anything_is_minted(rig: Rig) -> None:
    rig.store.set("TAKEN", b"existing-value")
    out = _draft(rig, secret_name="TAKEN")
    assert out["state"] == "secret_exists"
    assert rig.mutating_calls() == []
    rig.server.app_status = "active"
    out = rig.call(op="mint_token", app_id=APP, secret_name="TAKEN")
    assert out["state"] == "secret_exists"
    assert [c for c in rig.server.calls if c[1].endswith("/tokens")] == []
    assert rig.store.get("TAKEN") == b"existing-value"


# ---------------------------------------------------------------------------
# every non-human answer is refused, with zero server mutation
# ---------------------------------------------------------------------------


def test_cancel_is_a_decline_with_zero_retry(rig: Rig) -> None:
    out = _draft(rig)
    rig.answer(out["ask_id"], "Cancel")
    res = rig.call(op="publish_app", app_id=APP)
    assert res["state"] == "declined"
    assert not [c for c in rig.server.calls if c[1].endswith("/publish")]


def test_declined_to_answer_is_not_consent(rig: Rig) -> None:
    out = _draft(rig)
    rig.queue.decline(out["ask_id"], by="user")
    assert rig.call(op="publish_app", app_id=APP)["state"] == "declined"
    assert not [c for c in rig.server.calls if c[1].endswith("/publish")]


def test_answered_in_chat_is_never_consent(rig: Rig) -> None:
    out = _draft(rig)
    receipt = rig.queue.withdraw(
        out["ask_id"],
        reason="answered_in_chat",
        answers={integ.QUESTION_ID: ["Approve and publish"]},
    )
    assert receipt.get("ok"), receipt
    res = rig.call(op="publish_app", app_id=APP)
    assert res["state"] in ("not_human", "timed_out")
    assert not [c for c in rig.server.calls if c[1].endswith("/publish")]


def test_an_affirmative_answer_not_given_by_a_person_this_run_is_refused(rig: Rig) -> None:
    out = _draft(rig)
    rig.answer(out["ask_id"], "Approve and publish", person=False)
    res = rig.call(op="publish_app", app_id=APP)
    assert res["state"] == "timed_out"
    assert not [c for c in rig.server.calls if c[1].endswith("/publish")]


def test_a_typed_answer_is_neither_yes_nor_no(rig: Rig) -> None:
    out = _draft(rig)
    rig.answer(out["ask_id"], "yes please do it")
    assert rig.call(op="publish_app", app_id=APP)["state"] == "not_human"
    assert not [c for c in rig.server.calls if c[1].endswith("/publish")]


def test_timeout_keeps_the_draft_and_reask_files_a_fresh_commitment(rig: Rig) -> None:
    out = _draft(rig)
    old = rig.consent(out["ask_id"])["commitment"]
    rig.now[0] = BASE + (integ.ASK_TIMEOUT_S + 5) * 1000
    lapsed = rig.call(op="publish_app", app_id=APP)
    assert lapsed["state"] == "timed_out"
    assert not [c for c in rig.server.calls if c[1].endswith("/publish")]
    fresh = rig.call(op="publish_app", app_id=APP, reask=True)
    assert fresh["state"] == "queued" and fresh["ask_id"] != out["ask_id"]
    new = rig.consent(fresh["ask_id"])
    assert new["commitment"] != old and new["secret_name"] == "RADIENT_APP_AM_TOKEN"
    rig.answer(fresh["ask_id"], "Approve and publish")
    assert rig.call(op="publish_app", app_id=APP)["state"] == "done"


def test_a_replayed_commitment_maps_to_commitment_already_used(rig: Rig) -> None:
    out = _draft(rig)
    rig.server.commitments[rig.consent(out["ask_id"])["commitment"]]["used"] = True
    rig.answer(out["ask_id"], "Approve and publish")
    res = rig.call(op="publish_app", app_id=APP)
    assert res["state"] == "commitment_already_used" and res["code"] == "commitment_already_used"
    assert rig.server.minted == []


def test_an_ask_cited_for_a_different_action_grants_nothing(rig: Rig) -> None:
    rig.server.app_status = "active"
    first = rig.call(op="mint_token", app_id=APP, scopes=["chat:write"], secret_name="A_TOKEN")
    rig.answer(first["ask_id"], "Approve")
    # Same ask id, wider scope: not what the person approved.
    res = rig.call(
        op="mint_token",
        app_id=APP,
        scopes=["alerts:ingest"],
        secret_name="A_TOKEN",
        ask_id=first["ask_id"],
    )
    # The cited ask is filtered out by its action key, so a NEW card is filed
    # for the wider request instead of the old yes being spent on it.
    assert res["state"] == "queued" and res["ask_id"] != first["ask_id"]
    assert rig.server.minted == []


# ---------------------------------------------------------------------------
# the five-state server refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "body", "state", "needle"),
    [
        (
            403,
            {
                "error": "Team Integrations requires an active Radient Team plan or free trial.",
                "code": "team_plan_required",
                "details": {"trial_available": True},
            },
            "team_plan_required",
            integ.BILLING_URL,
        ),
        (
            403,
            {
                "error": "Only organization owners and admins can manage integrations.",
                "code": "insufficient_role",
            },
            "insufficient_role",
            "“Acme”",
        ),
    ],
)
def test_plan_and_role_refusals_map_to_their_user_states(
    rig: Rig, status: int, body: dict[str, Any], state: str, needle: str
) -> None:
    rig.server.refuse = (status, body)
    res = _draft(rig)
    assert res["state"] == state and needle in res["message"]
    assert rig.queue.records() == []


def test_flag_off_reads_as_unavailable(rig: Rig) -> None:
    rig.server.dark = True
    res = _draft(rig)
    assert res["state"] == "unavailable"
    status = rig.call(op="status")
    assert status["organizations"][0]["state"] == "unavailable"


def test_a_coded_not_found_is_not_mistaken_for_flag_off() -> None:
    refusal = integ.BridgeRefusal(
        "not_found", "The integration resource was not found.", http_status=404
    )
    assert integ.map_refusal(refusal).state == "refused"


def test_status_reports_ready_with_channels(rig: Rig) -> None:
    out = rig.call(op="status")
    (org,) = out["organizations"]
    assert org["state"] == "ready" and org["channels"][0]["name"] == "alerts-prod"


def test_revoke_runs_without_an_ask(rig: Rig) -> None:
    res = rig.call(op="revoke", app_id=APP, token_id="itk_" + "9" * 32)
    assert res["state"] == "done"
    assert rig.queue.records() == []


def test_ids_are_validated_before_any_path_is_built(rig: Rig) -> None:
    res = rig.call(op="publish_app", app_id="../../admin")
    assert res["state"] == "invalid"
    assert all("admin" not in p for (_, p, _) in rig.server.calls)


# ---------------------------------------------------------------------------
# the createIf gate
# ---------------------------------------------------------------------------


def test_the_tool_exists_only_with_a_person_a_seam_and_a_login(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(integrations_tool, "_gate_bridge_login", lambda: True)
    assert build_integrations_tool(rig.context(integrations_client_factory=None)) is not None
    assert build_integrations_tool(rig.context(ask_user=None)) is None
    assert build_integrations_tool(rig.context(integration_consent=None)) is None
    monkeypatch.setattr(integrations_tool, "_gate_bridge_login", lambda: False)
    assert build_integrations_tool(rig.context(integrations_client_factory=None)) is None


def test_the_tool_is_deferred_and_never_held_by_a_child() -> None:
    from local_operator.tools.deferral import DEFERRED_TOOL_PURPOSES, DEFERRED_TOOLS

    assert "integrations" in DEFERRED_TOOLS and "integrations" in DEFERRED_TOOL_PURPOSES


def test_rdi_credentials_are_masked_by_shape() -> None:
    from local_operator.redaction_shapes import _VENDOR_PATTERN

    for prefix in ("rdi_at_", "rdi_hk_", "rdi_whs_"):
        value = prefix + "Q3x9ZkP2mWv7LtR8nYb4"
        assert _VENDOR_PATTERN.search(f"token {value} here"), prefix


# ---------------------------------------------------------------------------
# the scope vocabulary: chat:history is read-only and opt-in
# ---------------------------------------------------------------------------


def test_chat_history_is_an_accepted_scope_and_unknown_scopes_still_refuse() -> None:
    """``chat:history`` joined the closed vocabulary; the gate itself did not loosen.

    Positive and negative arms live together so a future edit that widens
    ``check_scopes`` into a pass-through cannot turn this test green by accident.
    """
    assert integ.SCOPES == ("alerts:ingest", "chat:write", "chat:write.thread", "chat:history")
    assert integ.check_scopes(["chat:history"]) == ["chat:history"]
    assert integ.check_scopes([" chat:write ", "chat:history"]) == ["chat:write", "chat:history"]
    for bogus in ("chat:read", "chat:history.thread", "history", "chat:HISTORY"):
        with pytest.raises(integ.IntegrationRefusal) as info:
            integ.check_scopes(["chat:history", bogus])
        assert info.value.state == "invalid" and bogus in str(info.value)


def test_mint_token_with_chat_history_sends_it_through_and_the_default_stays_write_only(
    rig: Rig,
) -> None:
    """The read scope reaches the server verbatim and is never implied.

    A token minted without ``scopes`` must still be ``chat:write`` only: reading a
    channel's history is opt-in, so an operator approving the default card is not
    silently granting it.
    """
    rig.server.app_status = "active"
    out = rig.call(op="mint_token", app_id=APP, scopes=["chat:history"], secret_name="READER")
    assert out["state"] == "queued", out
    rig.answer(out["ask_id"], "Approve")
    done = rig.call(op="mint_token", app_id=APP, scopes=["chat:history"], secret_name="READER")
    assert done["state"] == "done", done
    minted = [
        b for (_, p, b) in rig.server.calls if p.endswith("/tokens") and b and not b.get("prepare")
    ]
    assert minted and minted[-1]["scopes"] == ["chat:history"]
    assert rig.consent(out["ask_id"])["review_snapshot"]["scopes"] == ["chat:history"]

    default = rig.call(op="mint_token", app_id=APP, secret_name="DEFAULT")
    assert default["state"] == "queued", default
    assert rig.consent(default["ask_id"])["review_snapshot"]["scopes"] == ["chat:write"]


def test_the_card_explains_chat_history_in_plain_words_as_read_only(rig: Rig) -> None:
    """The approval card names the scope AND says it reads but cannot post — the
    consent meaning a reviewer must not have to infer.

    English is pinned verbatim. Every other supported locale carries its own
    words for the key (the manifest gate owns parity), and the card renders them
    whenever that locale is in the shipped set; while a locale is un-shipped
    (its ledger row awaiting an independent audit) the card falls back to English
    by design, so the arm asserts the fallback rather than skipping the locale.
    """
    from local_operator.i18n import catalogues, text
    from local_operator.i18n.resolve import SUPPORTED_LOCALES, shipped_locales

    key = "wire.team_integrations.scope.chat_history"
    english = catalogues.load_catalogue("en", "wire.team_integrations")[key]
    assert english == "read recent messages in its channels (read-only; cannot post)"
    rig.server.app_status = "active"
    for locale in SUPPORTED_LOCALES:
        own = catalogues.load_catalogue(locale, "wire.team_integrations")[key]
        assert own and own != key, locale
        expected = own if locale in shipped_locales() else english
        text.set_active_locale(locale)
        try:
            out = rig.call(
                op="mint_token", app_id=APP, scopes=["chat:history"], secret_name=f"R_{locale}"
            )
        finally:
            text.set_active_locale("en")
        assert out["state"] == "queued", out
        record = rig.queue.find(out["ask_id"])
        assert record is not None
        question = record["questions"][0]["question"]
        assert f"chat:history ({expected})" in question, (locale, question)
        # With 12 shipped locales, leaving every ask open would exceed the
        # session's 8-open-ask cap before the loop finishes; settle each card
        # with its persisted decline label so no token is minted.
        rig.answer(out["ask_id"], str(rig.consent(out["ask_id"])["decline"]))
        assert rig.queue.open_records() == []


# ---------------------------------------------------------------------------
# get_app, enable_hook, and disable_hook (console-free hook lifecycle)
# ---------------------------------------------------------------------------


def _seed_hook(
    rig: Rig,
    *,
    hook_id: str = HOOK,
    status: str = "off",
    name: str = "Prod alerts",
    vendor: str = "alertmanager",
    revision: int = 2,
    routes: list[dict[str, Any]] | None = None,
    canary: str | None = CHANNEL_CANARY,
) -> dict[str, Any]:
    rig.server.app_status = "active"
    rig.server.app_scopes = ["alerts:ingest", "chat:write"]
    rig.server.channels = [
        {"id": CHANNEL, "name": "alerts-prod", "installed_app_ids": [APP]},
        {"id": CHANNEL_CANARY, "name": "alerts-canary", "installed_app_ids": [APP]},
    ]
    hook = {
        "id": hook_id,
        "name": name,
        "vendor": vendor,
        "status": status,
        "auth_mode": "bearer",
        "revision": revision,
        "routes": (
            routes
            if routes is not None
            else [
                {"match_labels": {"env": "prod"}, "target_conversation_id": CHANNEL},
                {"match_labels": {"sev": "p1"}, "target_conversation_id": CHANNEL},
            ]
        ),
        "canary_conversation_id": canary,
        "unmatched_action": "canary",
        "filters": {"min_severity": "warning"},
    }
    rig.server.hooks = [hook]
    return hook


def test_gated_method_and_path_support_enable_hook_and_refuse_unknown() -> None:
    assert integ.gated_method("enable_hook") == "PATCH"
    for op in ("publish_app", "mint_token", "rotate_token", "create_hook", "add_to_channel"):
        assert integ.gated_method(op) == "POST"
    assert (
        integ.gated_path(TENANT, "enable_hook", {"app_id": APP, "hook_id": HOOK})
        == f"/tenants/{TENANT}/integrations/apps/{APP}/hooks/{HOOK}"
    )
    with pytest.raises(integ.IntegrationRefusal) as exc:
        integ.gated_method("disable_hook")
    assert exc.value.state == "invalid"


def test_get_app_returns_sanitized_metadata_and_zero_secrets(rig: Rig) -> None:
    _seed_hook(rig, status="off")
    inst_secret = "synth_inst_" + "never_shown"
    token_secret = "rdi_at_" + "synthetic_token_never_shown"
    hook_secret = "rdi_hk_" + "synthetic_hook_never_shown"
    nested_secret = "synth_nested_" + "never_shown"
    rig.server.installations = [
        {
            "id": "ins_1",
            "conversation_id": CHANNEL,
            "wake_min_severity": "critical",
            "allow_deterministic_runbooks": True,
            "secret": inst_secret,
        }
    ]
    rig.server.tokens = [
        {
            "id": "itk_" + "5" * 32,
            "label": "ci-deploy",
            "prefix_hint": "AbCdEf",
            "scopes": ["chat:write"],
            "state": "active",
            "expires_at": "2027-01-01T00:00:00Z",
            "last_used_at": "2026-12-01T00:00:00Z",
            "secret": token_secret,
            "token_hash": "sha256:deadbeef",
        }
    ]
    route_sig_secret = "whsec_" + "nested_route_never_shown"
    filter_sig_secret = "whsec_" + "nested_filter_never_shown"
    webhook_secret = "rdi_whs_" + "nested_never_shown"
    raw_secret = "rdi_hk_" + "raw_never_shown"
    bearer_secret = "bearer_" + "never_shown"
    access_token_secret = "tok_" + "never_shown"
    client_secret = "cli_" + "never_shown"
    rig.server.hooks[0]["secret"] = hook_secret
    rig.server.hooks[0]["secret_hash"] = "sha256:cafebabe"
    rig.server.hooks[0]["secrets"] = [{"slot": "primary", "hash": "sha256:badfood"}]
    rig.server.hooks[0]["routes"] = [
        {
            "match_labels": {"env": "prod"},
            "target_conversation_id": CHANNEL,
            "signing_secret": route_sig_secret,
            "secret_hash": "sha256:routehash",
        }
    ]
    rig.server.hooks[0]["filters"] = {
        "min_severity": "warning",
        "secret": nested_secret,
        "signing_secret": filter_sig_secret,
        "webhook_secret": webhook_secret,
        "raw_secret": raw_secret,
        "bearer": bearer_secret,
        "access_token": access_token_secret,
        "client_secret": client_secret,
        "secret_name": "RADIENT_METADATA_KEPT",
        "token_count": 2,
    }

    assert integrations_tool._approval_tier({"op": "get_app", "app_id": APP}) == "read"
    out = rig.call(op="get_app", app_id=APP)
    assert out["ok"] is True and out["op"] == "get_app" and out["tenant_id"] == TENANT
    assert out["visibility"] == "full"
    assert out["app"] == {
        "id": APP,
        "name": "Alertmanager",
        "status": "active",
        "scopes": ["alerts:ingest", "chat:write"],
        "revision": 1,
        "description": "Prod alert ingestion",
    }
    assert out["installations"] == [
        {
            "id": "ins_1",
            "conversation_id": CHANNEL,
            "wake_min_severity": "critical",
            "allow_deterministic_runbooks": True,
            "configured_mentions": [],
        }
    ]
    assert len(out["hooks"]) == 1
    hook = out["hooks"][0]
    assert hook["id"] == HOOK
    assert hook["name"] == "Prod alerts"
    assert hook["vendor"] == "alertmanager"
    assert hook["status"] == "off"
    assert hook["auth_mode"] == "bearer"
    assert hook["revision"] == 2
    assert hook["routes"] == [{"match_labels": {"env": "prod"}, "target_conversation_id": CHANNEL}]
    assert hook["canary_conversation_id"] == CHANNEL_CANARY
    assert hook["unmatched_action"] == "canary"
    assert hook["filters"] == {
        "min_severity": "warning",
        "secret_name": "RADIENT_METADATA_KEPT",
        "token_count": 2,
    }
    assert hook["ingest_path"] == f"/v1/integrations/hooks/{HOOK}"
    assert out["tokens"] == [
        {
            "id": "itk_" + "5" * 32,
            "label": "ci-deploy",
            "prefix_hint": "AbCdEf",
            "scopes": ["chat:write"],
            "state": "active",
            "expires_at": "2027-01-01T00:00:00Z",
            "last_used_at": "2026-12-01T00:00:00Z",
        }
    ]
    transcript = rig.transcript_text()
    for forbidden in (
        token_secret,
        hook_secret,
        inst_secret,
        nested_secret,
        route_sig_secret,
        filter_sig_secret,
        webhook_secret,
        raw_secret,
        bearer_secret,
        access_token_secret,
        client_secret,
        "deadbeef",
        "cafebabe",
        "routehash",
        "badfood",
        "token_hash",
        "secret_hash",
        "signing_secret",
    ):
        assert forbidden not in transcript


def test_get_app_preserves_member_visibility_and_summary_fallback(rig: Rig) -> None:
    original = rig.server.handle

    def handle(method: str, path: str, body: dict[str, Any] | None) -> tuple[int, Any]:
        if method == "GET" and path.endswith(f"/apps/{APP}"):
            return 200, {
                "visibility": "member",
                "summary": {
                    "id": APP,
                    "name": "Alertmanager",
                    "icon_preset": "bell",
                    "status": "active",
                },
                "installations": [],
                "tokens": [],
                "hooks": [],
            }
        return original(method, path, body)

    rig.server.handle = handle
    out = rig.call(op="get_app", app_id=APP)
    assert out["ok"] is True
    assert out["visibility"] == "member"
    assert out["app"] == {
        "id": APP,
        "name": "Alertmanager",
        "status": "active",
        "scopes": None,
        "revision": None,
        "description": None,
    }
    assert out["installations"] == []
    assert out["hooks"] == []
    assert out["tokens"] == []

    # When the server omits visibility, get_app omits the key rather than inventing one.
    def handle_no_visibility(
        method: str, path: str, body: dict[str, Any] | None
    ) -> tuple[int, Any]:
        status, payload = original(method, path, body)
        if method == "GET" and path.endswith(f"/apps/{APP}") and isinstance(payload, dict):
            payload = dict(payload)
            payload.pop("visibility", None)
        return status, payload

    rig.server.handle = handle_no_visibility
    no_vis = rig.call(op="get_app", app_id=APP)
    assert no_vis["ok"] is True
    assert "visibility" not in no_vis


def test_get_app_refuses_invalid_app_id_before_request(rig: Rig) -> None:
    out = rig.call(op="get_app", app_id="../../admin")
    assert out["state"] == "invalid"
    assert all("admin" not in p for (_, p, _) in rig.server.calls)


def test_create_hook_summary_notes_starts_off_and_enable_hook_op(rig: Rig) -> None:
    rig.server.app_status = "active"
    args = {
        "op": "create_hook",
        "app_id": APP,
        "name": "Prod alerts",
        "vendor": "alertmanager",
        "channel_ids": [CHANNEL],
        "secret_name": "RADIENT_AM_HOOK",
    }
    first = rig.call(**args)
    assert first["state"] == "queued"
    rig.answer(first["ask_id"], "Approve")
    done = rig.call(**args)
    assert done["state"] == "done"
    assert done["hook"] == {
        "id": HOOK,
        "vendor": "alertmanager",
        "status": "off",
        "name": "Prod alerts",
        "revision": 1,
    }
    assert done["ingest_path"] == f"/v1/integrations/hooks/{HOOK}"
    assert "integrations op=enable_hook" in done["message"]
    assert "RADIENT_AM_HOOK" in done["message"]


def test_publish_app_with_initial_hook_supports_full_console_free_lifecycle(rig: Rig) -> None:
    draft = _draft(
        rig,
        scopes=["alerts:ingest"],
        credential="hook",
        vendor="alertmanager",
        secret_name="RADIENT_AM_INIT_HOOK",
    )
    assert draft["state"] == "queued"
    rig.answer(draft["ask_id"], "Approve and publish")

    published = rig.call(op="publish_app", app_id=APP)
    assert published["state"] == "done"
    assert published["hook"] == {
        "id": HOOK,
        "vendor": "alertmanager",
        "status": "off",
        "name": "Alertmanager",
        "revision": 1,
    }
    assert published["ingest_path"] == f"/v1/integrations/hooks/{HOOK}"
    assert "integrations op=enable_hook" in published["message"]
    assert rig.store.get("RADIENT_AM_INIT_HOOK") == rig.server.minted[0].encode()

    inspected = rig.call(op="get_app", app_id=APP)
    assert inspected["hooks"][0]["status"] == "off"
    assert inspected["hooks"][0]["ingest_path"] == f"/v1/integrations/hooks/{HOOK}"

    queued_on = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)
    assert queued_on["state"] == "queued"
    rig.answer(queued_on["ask_id"], "Approve")
    enabled = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)
    assert enabled["state"] == "done" and enabled["hook"]["status"] == "on"

    disabled = rig.call(op="disable_hook", app_id=APP, hook_id=HOOK)
    assert disabled["state"] == "done" and disabled["hook"]["status"] == "off"
    assert rig.server.minted[0] not in rig.transcript_text()


def test_enable_hook_full_two_step_consent_lifecycle(rig: Rig) -> None:
    _seed_hook(rig, status="off")
    first = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)
    assert first["state"] == "queued"
    assert first["app_id"] == APP and first["hook_id"] == HOOK

    # Prepare used PATCH on /hooks/{hook_id} with status=on + prepare=True.
    prepare_calls = [
        (m, p, b)
        for (m, p, b) in rig.server.calls
        if p.endswith(f"/hooks/{HOOK}") and (b or {}).get("prepare")
    ]
    assert prepare_calls == [
        (
            "PATCH",
            f"/tenants/{TENANT}/integrations/apps/{APP}/hooks/{HOOK}",
            {"status": "on", "prepare": True},
        )
    ]
    assert rig.mutating_calls() == []

    # Ask card names source, hook_name, app_name, org_name, deduplicated
    # routes + canary channels, app scopes, and Credential: none.
    record = rig.queue.find(first["ask_id"])
    assert record is not None and record["status"] == "open"
    question = record["questions"][0]
    text_body = question["question"]
    assert "Turn on alertmanager automation “Prod alerts” for “Alertmanager” in Acme?" in text_body
    assert "Channels: #alerts-prod, #alerts-canary" in text_body
    assert "alerts:ingest" in text_body and "chat:write" in text_body
    assert "Credential: none." in text_body
    assert [o["label"] for o in question["options"]] == ["Cancel", "Approve"]
    assert question.get("recommended") is None

    consent = rig.consent(first["ask_id"])
    assert consent["integration_op"] == "enable_hook"
    assert consent["credential"] == "" and consent["secret_name"] == ""
    assert consent["review_snapshot"] == {
        "revision": 1,
        "channel_ids": [CHANNEL, CHANNEL_CANARY],
        "scopes": ["alerts:ingest", "chat:write"],
        "hook_id": HOOK,
        "hook_revision": 2,
    }

    # Calling again before answer reuses the open card without hitting prepare.
    before = len(rig.server.calls)
    reused = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)
    assert reused["state"] == "queued" and reused["ask_id"] == first["ask_id"]
    assert [c for c in rig.server.calls[before:] if c[1] != "/messaging/status"] == []

    # Human approves -> PATCH with frozen commitment and ask_ref flips status to "on".
    frozen = consent["commitment"]
    rig.answer(first["ask_id"], "Approve")
    done = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)
    assert done["ok"] is True and done["op"] == "enable_hook" and done["state"] == "done"
    assert done["hook"] == {
        "id": HOOK,
        "vendor": "alertmanager",
        "status": "on",
        "name": "Prod alerts",
        "revision": 3,
    }
    assert done["ingest_path"] == f"/v1/integrations/hooks/{HOOK}"
    confirmed = [
        (m, p, b)
        for (m, p, b) in rig.server.calls
        if p.endswith(f"/hooks/{HOOK}") and not (b or {}).get("prepare")
    ]
    assert confirmed == [
        (
            "PATCH",
            f"/tenants/{TENANT}/integrations/apps/{APP}/hooks/{HOOK}",
            {
                "status": "on",
                "confirmation_commitment": frozen,
                "ask_ref": f"lop:s1:{first['ask_id']}",
            },
        )
    ]

    # Spent consent cannot be reused after disabling the hook: must queue a fresh ask.
    off = rig.call(op="disable_hook", app_id=APP, hook_id=HOOK)
    assert off["state"] == "done" and off["hook"]["status"] == "off"
    re_enable = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)
    assert re_enable["state"] == "queued" and re_enable["ask_id"] != first["ask_id"]
    assert rig.server.hooks[0]["status"] == "off"


def test_enable_hook_already_on_short_circuits_without_prepare_or_card(rig: Rig) -> None:
    _seed_hook(rig, status="on")
    out = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)
    assert out["ok"] is True
    assert out["op"] == "enable_hook"
    assert out["state"] == "done"
    assert out["already_on"] is True
    assert out["hook"]["id"] == HOOK and out["hook"]["status"] == "on"
    assert out["message"] == "This automation is already on."
    assert rig.queue.records() == []
    assert [c for c in rig.server.calls if c[0] == "PATCH"] == []


def test_enable_hook_refuses_unknown_hook_via_server_and_invalid_hook_id_before_request(
    rig: Rig,
) -> None:
    _seed_hook(rig, status="off")
    missing_id = "ihk_" + "9" * 32
    missing = rig.call(op="enable_hook", app_id=APP, hook_id=missing_id)
    assert missing["ok"] is False
    assert missing["state"] == "refused"
    assert missing["code"] == "not_found"
    assert rig.queue.records() == []
    assert [
        (m, p, b) for (m, p, b) in rig.server.calls if m == "PATCH" and p.endswith(missing_id)
    ] == [
        (
            "PATCH",
            f"/tenants/{TENANT}/integrations/apps/{APP}/hooks/{missing_id}",
            {"status": "on", "prepare": True},
        )
    ]
    assert rig.mutating_calls() == []

    bad = rig.call(op="enable_hook", app_id=APP, hook_id="../../admin")
    assert bad["state"] == "invalid"
    assert all("admin" not in p for (_, p, _) in rig.server.calls)


@pytest.mark.parametrize(
    ("http_status", "server_code", "expected_state"),
    [
        (403, "insufficient_role", "insufficient_role"),
        (402, "team_plan_required", "team_plan_required"),
    ],
)
def test_enable_hook_member_visibility_surfaces_authoritative_server_refusal(
    rig: Rig, http_status: int, server_code: str, expected_state: str
) -> None:
    """Redacted member GET (/apps/:id with visibility=member, hooks=[]) must still reach
    PATCH .../hooks/:id (prepare: true) so agent-server returns 403 insufficient_role
    (or 402/403 team_plan_required) mapped to RFC U5 with org name and zero ask cards.
    """

    original = rig.server.handle

    def handle(method: str, path: str, body: dict[str, Any] | None) -> tuple[int, Any]:
        if method == "GET" and path.endswith(f"/apps/{APP}"):
            rig.server.calls.append((method, path, body))
            return 200, {
                "visibility": "member",
                "summary": {
                    "id": APP,
                    "name": "Alertmanager",
                    "icon_preset": "bell",
                    "status": "active",
                },
                "installations": [],
                "tokens": [],
                "hooks": [],
            }
        if method == "PATCH" and path.endswith(f"/hooks/{HOOK}"):
            rig.server.calls.append((method, path, body))
            return http_status, {
                "error": f"refused: {server_code}",
                "code": server_code,
            }
        return original(method, path, body)

    rig.server.handle = handle
    out = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)
    assert out["ok"] is False
    assert out["state"] == expected_state
    assert out["code"] == server_code
    assert "Acme" in out["message"]
    assert rig.queue.records() == []
    assert [c for c in rig.server.calls if c[0] == "PATCH"] == [
        (
            "PATCH",
            f"/tenants/{TENANT}/integrations/apps/{APP}/hooks/{HOOK}",
            {"status": "on", "prepare": True},
        )
    ]


def test_enable_hook_decline_timeout_and_not_human_refuse_without_mutating(rig: Rig) -> None:
    _seed_hook(rig, status="off")
    # 1. Cancel -> declined, no retry without reask=True
    first = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)
    rig.answer(first["ask_id"], "Cancel")
    assert rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)["state"] == "declined"
    assert rig.mutating_calls() == []

    # 2. Timeout -> timed_out, reask=True files fresh card
    rig.now[0] += 1
    second = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK, reask=True)
    assert second["state"] == "queued" and second["ask_id"] != first["ask_id"]
    rig.now[0] += (integ.ASK_TIMEOUT_S + 5) * 1000
    assert rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)["state"] == "timed_out"
    assert rig.mutating_calls() == []

    # 3. Withdrawn answered_in_chat -> not_human or timed_out, never mutates
    rig.now[0] += 1
    third = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK, reask=True)
    assert third["state"] == "queued"
    rig.queue.withdraw(
        third["ask_id"],
        reason="answered_in_chat",
        answers={integ.QUESTION_ID: ["Approve"]},
    )
    assert rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)["state"] in (
        "not_human",
        "timed_out",
    )
    assert rig.mutating_calls() == []

    # 3b. Withdrawn moot -> not_human, never mutates
    rig.now[0] += 1
    moot = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK, reask=True)
    assert moot["state"] == "queued"
    rig.queue.withdraw(moot["ask_id"], reason="moot")
    assert rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)["state"] == "not_human"
    assert rig.mutating_calls() == []

    # 4. Typed text answer -> not_human, never mutates
    rig.now[0] += 1
    fourth = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK, reask=True)
    rig.answer(fourth["ask_id"], "go ahead")
    assert rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)["state"] == "not_human"
    assert rig.mutating_calls() == []


@pytest.mark.parametrize("status", ["draft", "active", "paused"])
def test_update_app_metadata_has_no_widening_ask_or_commitment(rig: Rig, status: str) -> None:
    rig.server.app_status = status
    assert integrations_tool._approval_tier({"op": "update_app", "app_id": APP}) == "write"
    renamed = rig.call(op="update_app", app_id=APP, name="  Cafe\u0301  ")
    assert renamed == {
        "ok": True,
        "op": "update_app",
        "state": "done",
        "tenant_id": TENANT,
        "app_id": APP,
        "name": "Café",
        "description": "Prod alert ingestion",
        "status": status,
        "revision": 2,
    }
    out = rig.call(op="update_app", app_id=APP, description="")
    assert out["ok"] and out["description"] == "" and out["status"] == status
    path = f"/tenants/{TENANT}/integrations/apps/{APP}"
    assert rig.mutating_calls() == [
        ("PATCH", path, {"name": "Café"}),
        ("PATCH", path, {"description": ""}),
    ]
    assert "confirmation_commitment" not in rig.transcript_text()
    assert "initial_credential" not in rig.transcript_text()
    assert all(secret not in rig.transcript_text() for secret in rig.server.commitments)


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"name": None},
        {"name": "  "},
        {"description": None},
        {"name": "界" * 41},
        {"description": "界" * 281},
        {"description": "a\nb"},
        {"name": "Valid", "scopes": []},
        {"name": "Valid", "status": "active"},
        {"name": "Valid", "credential": "none"},
        {"name": "Valid", "ask_id": "ask_fake"},
    ],
)
def test_update_app_refuses_invalid_fields_before_transport(
    rig: Rig, fields: dict[str, Any]
) -> None:
    assert rig.call(op="update_app", app_id=APP, **fields).get("ok") is not True
    assert rig.server.calls == []


def test_disable_hook_runs_ungated_patch_and_refuses_invalid_ids(rig: Rig) -> None:
    _seed_hook(rig, status="on")
    assert integrations_tool._approval_tier({"op": "disable_hook", "app_id": APP}) == "write"
    assert (
        integrations_tool._describe_approval(
            {"op": "disable_hook", "app_id": APP, "hook_id": HOOK}, "/"
        )
        == f"integrations disable_hook {APP} {HOOK}"
    )

    out = rig.call(op="disable_hook", app_id=APP, hook_id=HOOK)
    assert out["ok"] is True
    assert out["op"] == "disable_hook"
    assert out["state"] == "done"
    assert out["hook"] == {
        "id": HOOK,
        "vendor": "alertmanager",
        "status": "off",
        "name": "Prod alerts",
        "revision": 3,
    }
    assert out["message"] == "Automation turned off on Radient."
    assert rig.queue.records() == []
    assert [(m, p, b) for (m, p, b) in rig.server.calls if m == "PATCH"] == [
        ("PATCH", f"/tenants/{TENANT}/integrations/apps/{APP}/hooks/{HOOK}", {"status": "off"})
    ]

    before = len(rig.server.calls)
    bad_hook = rig.call(op="disable_hook", app_id=APP, hook_id="not-a-hook")
    assert bad_hook["state"] == "invalid"
    bad_app = rig.call(op="disable_hook", app_id="../bad", hook_id=HOOK)
    assert bad_app["state"] == "invalid"
    assert [c for c in rig.server.calls[before:] if c[0] == "PATCH"] == []


# ---------------------------------------------------------------------------
# update_channel (PATCH installation: widening consent, strict narrowing, no-op)
# ---------------------------------------------------------------------------


def _seed_installation(
    rig: Rig,
    *,
    conversation_id: str = CHANNEL,
    wake_min_severity: str = "sev2",
    configured_mentions: list[str] | None = None,
    allow_deterministic_runbooks: bool = False,
    hook_status: str = "on",
) -> dict[str, Any]:
    _seed_hook(rig, status=hook_status)
    inst: dict[str, Any] = {
        "id": "ins_1",
        "conversation_id": conversation_id,
        "wake_min_severity": wake_min_severity,
        "allow_deterministic_runbooks": allow_deterministic_runbooks,
        "posting_revision": 7,
    }
    if configured_mentions is not None:
        inst["configured_mentions"] = list(configured_mentions)
    rig.server.installations = [inst]
    return inst


def test_update_channel_helpers_and_routing() -> None:
    assert integ.gated_method("update_channel") == "PATCH"
    assert (
        integ.gated_path(TENANT, "update_channel", {"app_id": APP, "conversation_id": CHANNEL})
        == f"/tenants/{TENANT}/integrations/apps/{APP}/installations/{CHANNEL}"
    )
    assert [integ.wake_severity_rank(s) for s in ("none", "sev1", "sev2", "sev3", "sev4")] == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert integ.wake_severity_rank("") == 2
    assert integ.wake_severity_rank(None) == 2
    assert integ.check_wake_min_severity("sev3") == "sev3"
    for bad_sev in ("", "critical", "SEV2", "p1", None):
        with pytest.raises(integ.IntegrationRefusal) as exc:
            integ.check_wake_min_severity(bad_sev)
        assert exc.value.state == "invalid"

    assert integ.check_configured_mentions([]) == []
    assert integ.check_configured_mentions([AGENT_B, AGENT_A, AGENT_B]) == [AGENT_A, AGENT_B]
    for bad_ep in ("", "bep_", "not_bep_123", "bep_../x", "bep_a b", "bep_" + "a" * 61):
        with pytest.raises(integ.IntegrationRefusal) as exc:
            integ.check_configured_mentions([bad_ep])
        assert exc.value.state == "invalid"
    too_many = [f"bep_agent_{i:02d}" for i in range(integ.MAX_CONFIGURED_MENTIONS + 1)]
    with pytest.raises(integ.IntegrationRefusal) as exc:
        integ.check_configured_mentions(too_many)
    assert exc.value.state == "invalid"


def test_get_app_filters_malformed_configured_mentions_and_normalizes_omitted(rig: Rig) -> None:
    inst_secret = "rdi_at_" + "mentions_secret_never_shown"
    _seed_hook(rig, status="on")
    rig.server.installations = [
        {
            "id": "ins_malformed",
            "conversation_id": CHANNEL,
            "wake_min_severity": "sev2",
            "allow_deterministic_runbooks": False,
            "configured_mentions": [
                AGENT_A,
                "SYNTHETIC_NON_ENDPOINT_VALUE",
                "bep_",
                "bep_bad space",
                f"{AGENT_B}\nSettings: unchanged",
                "bep_" + "a" * 61,
                123,
                None,
                {"id": AGENT_B},
                AGENT_B,
            ],
            "secret": inst_secret,
            "secret_hash": "sha256:mentionshash",
            "token_hash": "sha256:mentionstokenhash",
        },
        {
            "id": "ins_omitted",
            "conversation_id": CHANNEL_CANARY,
            "wake_min_severity": "sev1",
            "allow_deterministic_runbooks": False,
        },
        {
            "id": "ins_null",
            "conversation_id": CHANNEL_CANARY,
            "wake_min_severity": "none",
            "allow_deterministic_runbooks": False,
            "configured_mentions": None,
        },
    ]
    out = rig.call(op="get_app", app_id=APP)
    assert out["ok"] is True
    assert out["installations"] == [
        {
            "id": "ins_malformed",
            "conversation_id": CHANNEL,
            "wake_min_severity": "sev2",
            "allow_deterministic_runbooks": False,
            "configured_mentions": [AGENT_A, AGENT_B],
        },
        {
            "id": "ins_omitted",
            "conversation_id": CHANNEL_CANARY,
            "wake_min_severity": "sev1",
            "allow_deterministic_runbooks": False,
            "configured_mentions": [],
        },
        {
            "id": "ins_null",
            "conversation_id": CHANNEL_CANARY,
            "wake_min_severity": "none",
            "allow_deterministic_runbooks": False,
            "configured_mentions": [],
        },
    ]
    transcript = rig.transcript_text()
    assert "SYNTHETIC_NON_ENDPOINT_VALUE" not in transcript
    assert inst_secret not in transcript
    assert "mentionshash" not in transcript
    assert "mentionstokenhash" not in transcript


def test_update_channel_widening_severity_full_two_step_consent_lifecycle(rig: Rig) -> None:
    _seed_installation(rig, wake_min_severity="sev2", hook_status="on")
    args = {
        "op": "update_channel",
        "app_id": APP,
        "channel_ids": [CHANNEL],
        "wake_min_severity": "sev3",
    }
    first = rig.call(**args)
    assert first["ok"] is True
    assert first["state"] == "queued"
    assert first["app_id"] == APP and first["conversation_id"] == CHANNEL

    prepare_calls = [
        (m, p, b)
        for (m, p, b) in rig.server.calls
        if p.endswith(f"/installations/{CHANNEL}") and (b or {}).get("prepare")
    ]
    assert prepare_calls == [
        (
            "PATCH",
            f"/tenants/{TENANT}/integrations/apps/{APP}/installations/{CHANNEL}",
            {"wake_min_severity": "sev3", "prepare": True},
        )
    ]
    assert rig.mutating_calls() == []

    record = rig.queue.find(first["ask_id"])
    assert record is not None and record["status"] == "open"
    question = record["questions"][0]
    text_body = question["question"]
    assert "Update #alerts-prod settings for “Alertmanager” in Acme?" in text_body
    assert "Channels: #alerts-prod" in text_body
    assert "Settings: wake_min_severity: sev2 → sev3" in text_body
    assert "Credential: none." in text_body
    assert [o["label"] for o in question["options"]] == ["Cancel", "Approve"]
    assert question.get("recommended") is None

    # Repeat before answer reuses open card without hitting prepare again.
    before = len(rig.server.calls)
    reused = rig.call(**args)
    assert reused["state"] == "queued" and reused["ask_id"] == first["ask_id"]
    assert [c for c in rig.server.calls[before:] if c[1] != "/messaging/status"] == []

    # Human approves -> confirmed PATCH updates installation while preserving active hook.
    frozen = rig.consent(first["ask_id"])["commitment"]
    rig.answer(first["ask_id"], "Approve")
    done = rig.call(**args)
    assert done["ok"] is True
    assert done["op"] == "update_channel"
    assert done["state"] == "done"
    assert done["installation"] == {
        "id": "ins_1",
        "conversation_id": CHANNEL,
        "wake_min_severity": "sev3",
        "allow_deterministic_runbooks": False,
        "configured_mentions": [],
    }
    assert rig.server.hooks[0]["status"] == "on"
    assert rig.server.installations[0]["posting_revision"] == 7
    confirmed = [
        (m, p, b)
        for (m, p, b) in rig.server.calls
        if p.endswith(f"/installations/{CHANNEL}") and not (b or {}).get("prepare")
    ]
    assert confirmed == [
        (
            "PATCH",
            f"/tenants/{TENANT}/integrations/apps/{APP}/installations/{CHANNEL}",
            {
                "wake_min_severity": "sev3",
                "confirmation_commitment": frozen,
                "ask_ref": f"lop:s1:{first['ask_id']}",
            },
        )
    ]

    # Repeating the exact same call after completion short-circuits as an effective no-op.
    before_noop = len(rig.server.calls)
    noop = rig.call(**args)
    assert noop["ok"] is True and noop["unchanged"] is True
    assert [c for c in rig.server.calls[before_noop:] if c[0] == "PATCH"] == []


@pytest.mark.parametrize(
    ("initial", "update", "expected_snippet"),
    [
        (
            {"configured_mentions": []},
            {"configured_mentions": [AGENT_A]},
            f"configured_mentions: none → {AGENT_A}",
        ),
        (
            {"allow_deterministic_runbooks": False},
            {"allow_deterministic_runbooks": True},
            "allow_deterministic_runbooks: false → true",
        ),
        (
            {
                "wake_min_severity": "sev3",
                "configured_mentions": [AGENT_A],
                "allow_deterministic_runbooks": False,
            },
            {
                "wake_min_severity": "sev2",  # narrows
                "allow_deterministic_runbooks": True,  # widens -> overall widening!
            },
            "wake_min_severity: sev3 → sev2; allow_deterministic_runbooks: false → true",
        ),
        (
            {"configured_mentions": [AGENT_A]},
            {"configured_mentions": [AGENT_B]},  # removes A, adds B -> widening!
            f"configured_mentions: {AGENT_A} → {AGENT_B}",
        ),
    ],
)
def test_update_channel_widening_and_mixed_axes_require_consent_card(
    rig: Rig,
    initial: dict[str, Any],
    update: dict[str, Any],
    expected_snippet: str,
) -> None:
    _seed_installation(rig, **initial)
    args = {"op": "update_channel", "app_id": APP, "channel_ids": [CHANNEL], **update}
    first = rig.call(**args)
    assert first["state"] == "queued", first
    record = rig.queue.find(first["ask_id"])
    assert record is not None
    assert expected_snippet in record["questions"][0]["question"]
    assert rig.mutating_calls() == []

    rig.answer(first["ask_id"], "Approve")
    done = rig.call(**args)
    assert done["ok"] is True and done["state"] == "done"
    assert rig.server.hooks[0]["status"] == "on"


@pytest.mark.parametrize(
    ("initial", "update", "expected_inst"),
    [
        (
            {"wake_min_severity": "sev3"},
            {"wake_min_severity": "sev2"},
            {
                "wake_min_severity": "sev2",
                "configured_mentions": [],
                "allow_deterministic_runbooks": False,
            },
        ),
        (
            {"wake_min_severity": ""},  # effective sev2 -> sev1 narrows
            {"wake_min_severity": "sev1"},
            {
                "wake_min_severity": "sev1",
                "configured_mentions": [],
                "allow_deterministic_runbooks": False,
            },
        ),
        (
            {"configured_mentions": [AGENT_A, AGENT_B]},
            {"configured_mentions": [AGENT_A]},
            {
                "wake_min_severity": "sev2",
                "configured_mentions": [AGENT_A],
                "allow_deterministic_runbooks": False,
            },
        ),
        (
            {"configured_mentions": [AGENT_A]},
            {"configured_mentions": []},  # explicit empty list clears mentions
            {
                "wake_min_severity": "sev2",
                "configured_mentions": [],
                "allow_deterministic_runbooks": False,
            },
        ),
        (
            {"allow_deterministic_runbooks": True},
            {"allow_deterministic_runbooks": False},
            {
                "wake_min_severity": "sev2",
                "configured_mentions": [],
                "allow_deterministic_runbooks": False,
            },
        ),
    ],
)
def test_update_channel_strict_narrowing_applies_immediately_without_card(
    rig: Rig,
    initial: dict[str, Any],
    update: dict[str, Any],
    expected_inst: dict[str, Any],
) -> None:
    _seed_installation(rig, **initial)
    assert integrations_tool._approval_tier({"op": "update_channel", "app_id": APP}) == "write"
    assert (
        integrations_tool._describe_approval(
            {"op": "update_channel", "app_id": APP, "channel_ids": [CHANNEL]}, "/"
        )
        == f"integrations update_channel {APP} {CHANNEL}"
    )

    out = rig.call(op="update_channel", app_id=APP, channel_ids=[CHANNEL], **update)
    assert out["ok"] is True
    assert out["op"] == "update_channel"
    assert out["state"] == "done"
    assert out["installation"] == {"id": "ins_1", "conversation_id": CHANNEL, **expected_inst}
    assert rig.queue.records() == []
    assert rig.server.hooks[0]["status"] == "on"
    patch_calls = [(m, p, b) for (m, p, b) in rig.server.calls if m == "PATCH"]
    assert patch_calls == [
        ("PATCH", f"/tenants/{TENANT}/integrations/apps/{APP}/installations/{CHANNEL}", update)
    ]


@pytest.mark.parametrize(
    ("initial", "update"),
    [
        ({"wake_min_severity": ""}, {"wake_min_severity": "sev2"}),
        ({"wake_min_severity": "sev2"}, {"wake_min_severity": "sev2"}),
        ({"configured_mentions": None}, {"configured_mentions": []}),
        ({"configured_mentions": []}, {"configured_mentions": []}),
        (
            {"configured_mentions": [AGENT_A, AGENT_B]},
            {"configured_mentions": [AGENT_B, AGENT_A, AGENT_B]},
        ),
        ({"allow_deterministic_runbooks": False}, {"allow_deterministic_runbooks": False}),
    ],
)
def test_update_channel_effective_noop_short_circuits_without_patch_or_card(
    rig: Rig, initial: dict[str, Any], update: dict[str, Any]
) -> None:
    _seed_installation(rig, **initial)
    out = rig.call(op="update_channel", app_id=APP, channel_ids=[CHANNEL], **update)
    assert out["ok"] is True
    assert out["op"] == "update_channel"
    assert out["state"] == "done"
    assert out["unchanged"] is True
    assert out["installation"]["conversation_id"] == CHANNEL
    assert rig.queue.records() == []
    assert [c for c in rig.server.calls if c[0] == "PATCH"] == []


def test_update_channel_negative_validation_and_not_installed(rig: Rig) -> None:
    _seed_installation(rig)
    before = len(rig.server.calls)

    # Missing all three update fields
    missing_fields = rig.call(op="update_channel", app_id=APP, channel_ids=[CHANNEL])
    assert missing_fields["state"] == "invalid"

    # Zero or >1 channel_ids
    no_ch = rig.call(op="update_channel", app_id=APP, wake_min_severity="sev3")
    assert no_ch["state"] == "invalid"
    two_ch = rig.call(
        op="update_channel",
        app_id=APP,
        channel_ids=[CHANNEL, CHANNEL_CANARY],
        wake_min_severity="sev3",
    )
    assert two_ch["state"] == "invalid"

    # Bad bep_ mention
    bad_mention = rig.call(
        op="update_channel",
        app_id=APP,
        channel_ids=[CHANNEL],
        configured_mentions=["not_an_endpoint"],
    )
    assert bad_mention["state"] == "invalid"

    # Invalid wake_min_severity rejected by schema validation before any HTTP call
    async def _invoke_bad_sev() -> ToolResult:
        return await execute_integrations(
            "tc-bad-sev",
            {
                "op": "update_channel",
                "app_id": APP,
                "channel_ids": [CHANNEL],
                "wake_min_severity": "critical",
            },
            None,
            None,
            rig.context(),
        )

    raw_bad = asyncio.run(_invoke_bad_sev())
    assert raw_bad.is_error is True
    assert [c for c in rig.server.calls[before:] if c[0] == "PATCH"] == []

    # App not installed in target channel -> clean not_found with helpful message, no card
    uninstalled = rig.call(
        op="update_channel",
        app_id=APP,
        channel_ids=[CHANNEL_CANARY],
        wake_min_severity="sev3",
    )
    assert uninstalled["ok"] is False
    assert uninstalled["state"] == "refused"
    assert uninstalled["code"] == "not_found"
    assert "add_to_channel" in uninstalled["message"]
    assert rig.queue.records() == []


@pytest.mark.parametrize(
    ("http_status", "server_code", "expected_state"),
    [
        (403, "insufficient_role", "insufficient_role"),
        (402, "team_plan_required", "team_plan_required"),
    ],
)
def test_update_channel_member_visibility_surfaces_authoritative_server_refusal(
    rig: Rig, http_status: int, server_code: str, expected_state: str
) -> None:
    original = rig.server.handle

    def handle(method: str, path: str, body: dict[str, Any] | None) -> tuple[int, Any]:
        if method == "GET" and path.endswith(f"/apps/{APP}"):
            rig.server.calls.append((method, path, body))
            return 200, {
                "visibility": "member",
                "summary": {"id": APP, "name": "Alertmanager", "status": "active"},
                "installations": [],
                "tokens": [],
                "hooks": [],
            }
        if method == "PATCH" and path.endswith(f"/installations/{CHANNEL}"):
            rig.server.calls.append((method, path, body))
            return http_status, {"error": f"refused: {server_code}", "code": server_code}
        return original(method, path, body)

    rig.server.handle = handle
    out = rig.call(op="update_channel", app_id=APP, channel_ids=[CHANNEL], wake_min_severity="sev3")
    assert out["ok"] is False
    assert out["state"] == expected_state
    assert out["code"] == server_code
    assert "Acme" in out["message"]
    assert rig.queue.records() == []


def test_update_channel_decline_timeout_not_human_and_reused_commitment(rig: Rig) -> None:
    _seed_installation(rig, wake_min_severity="sev2")
    args = {
        "op": "update_channel",
        "app_id": APP,
        "channel_ids": [CHANNEL],
        "wake_min_severity": "sev3",
    }

    # 1. Cancel -> declined
    first = rig.call(**args)
    rig.answer(first["ask_id"], "Cancel")
    assert rig.call(**args)["state"] == "declined"
    assert rig.mutating_calls() == []

    # 2. Timeout -> timed_out
    rig.now[0] += 1
    second = rig.call(**args, reask=True)
    assert second["state"] == "queued" and second["ask_id"] != first["ask_id"]
    rig.now[0] += (integ.ASK_TIMEOUT_S + 5) * 1000
    assert rig.call(**args)["state"] == "timed_out"
    assert rig.mutating_calls() == []

    # 3. Withdrawn -> not_human
    rig.now[0] += 1
    third = rig.call(**args, reask=True)
    rig.queue.withdraw(third["ask_id"], reason="moot")
    assert rig.call(**args)["state"] == "not_human"
    assert rig.mutating_calls() == []

    # 4. Server commitment already spent -> commitment_already_used
    rig.now[0] += 1
    fourth = rig.call(**args, reask=True)
    digest = rig.consent(fourth["ask_id"])["commitment"]
    rig.server.commitments[digest]["used"] = True
    rig.answer(fourth["ask_id"], "Approve")
    spent = rig.call(**args)
    assert spent["ok"] is False
    assert spent["state"] == "commitment_already_used"
    assert rig.server.installations[0]["wake_min_severity"] == "sev2"


@pytest.mark.parametrize(
    "blank_channel_name",
    [
        "\n\r\t \x1b[31m\u202e\x00",
        "   \u2028\u2029\u2066  ",
        "#   \n\x1b[0m\u202e",
        "###",
    ],
)
def test_update_channel_control_only_channel_name_falls_back_to_conversation_id(
    rig: Rig, blank_channel_name: str
) -> None:
    _seed_installation(rig, wake_min_severity="sev2")
    rig.server.channels = [{"id": CHANNEL, "name": blank_channel_name, "installed_app_ids": [APP]}]
    out = rig.call(
        op="update_channel",
        app_id=APP,
        channel_ids=[CHANNEL],
        wake_min_severity="sev3",
    )
    assert out["ok"] is True and out["state"] == "queued"
    record = rig.queue.find(out["ask_id"])
    assert record is not None
    question_text = record["questions"][0]["question"]
    lines = question_text.splitlines()
    assert lines == [
        f"Update {CHANNEL} settings for “Alertmanager” in Acme?",
        f"Channels: {CHANNEL}",
        "Settings: wake_min_severity: sev2 → sev3",
        "Credential: none.",
    ]
    assert f"#{CHANNEL}" not in question_text
    assert "Update # " not in question_text
    assert "Channels: #\n" not in question_text
