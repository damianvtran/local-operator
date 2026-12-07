"""Regressions for round-one frozen Team Integration consent findings.

These use the existing fake HTTP transport and real consent queue/store; they
are not live agent-server evidence and synthetic answers are not operator consent.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.unit.team_bridge.test_integrations_tool import (
    AGENT_A,
    APP,
    CHANNEL,
    CHANNEL_CANARY,
    HOOK,
    Rig,
    _draft,
    _seed_hook,
    _seed_installation,
)

TOKEN = "itk_" + "7" * 32


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return Rig(tmp_path, monkeypatch)


def _effective_detail(rig):
    original = rig.server.handle

    def handle(method, path, body):
        if path.endswith(f"/tokens/{TOKEN}/rotate") and (body or {}).get("prepare"):
            return 200, {"prepared": True, "commitment": rig.server._commit("rotate_token")}
        status, result = original(method, path, body)
        if path.endswith(f"/apps/{APP}") and method == "GET":
            result["installations"] = [{"conversation_id": CHANNEL}]
            result["tokens"] = [{"id": TOKEN, "scopes": ["alerts:ingest", "chat:write.thread"]}]
        return status, result

    rig.server.handle = handle


@pytest.mark.parametrize("op", ["create_hook", "mint_token", "rotate_token"])
def test_every_credential_card_discloses_effective_destinations_and_scopes(rig, op):
    _effective_detail(rig)
    args: dict[str, Any] = dict(op=op, app_id=APP, secret_name="SYNTHETIC_EFFECTIVE_GRANT")
    if op == "create_hook":
        args.update(vendor="generic", name="Build alerts", channel_ids=[CHANNEL])
    elif op == "mint_token":
        args["scopes"] = ["chat:write"]
    else:
        args["token_id"] = TOKEN
        rig.store.set("SYNTHETIC_EFFECTIVE_GRANT", b"old-synthetic-credential")
    result = rig.call(**args)
    assert result["state"] == "queued", result
    record = rig.queue.find(result["ask_id"])
    assert record is not None
    question = record["questions"][0]
    assert "#alerts-prod" in question["question"]
    assert "SYNTHETIC_EFFECTIVE_GRANT" in question["question"]
    snapshot = record["consent"]["review_snapshot"]
    assert snapshot["channel_ids"] == [CHANNEL]
    assert snapshot["revision"] == 1
    if op == "mint_token":
        assert snapshot["scopes"] == ["chat:write"]
        assert "chat:write" in question["question"]
    elif op == "rotate_token":
        assert snapshot["scopes"] == ["alerts:ingest", "chat:write.thread"]
        assert all(scope in question["question"] for scope in snapshot["scopes"])


@pytest.mark.parametrize("side", ["app", "commitment"])
@pytest.mark.parametrize("revision", [None, 0, True, "1", 1.0, 2])
def test_reprepared_publish_refuses_missing_invalid_or_changed_revision_before_filing(
    rig, side, revision
):
    first = _draft(rig)
    rig.answer(first["ask_id"], "Cancel")
    before = len(rig.queue.records())
    original = rig.server.handle

    def handle(method, path, body):
        status, result = original(method, path, body)
        if side == "app" and path.endswith(f"/apps/{APP}") and method == "GET":
            result["app"]["revision"] = revision
        if side == "commitment" and path.endswith("/publish") and (body or {}).get("prepare"):
            result["commitment"]["revision"] = revision
        return status, result

    rig.server.handle = handle
    result = rig.call(op="publish_app", app_id=APP, reask=True)
    assert result["state"] == "refused", result
    assert "revision" in result["message"]
    assert len(rig.queue.records()) == before
    assert not rig.server.minted
    assert rig.server.app_status == "draft"


def test_initial_draft_revision_must_match_its_commitment(rig):
    original = rig.server.handle

    def handle(method, path, body):
        status, result = original(method, path, body)
        if method == "POST" and path.endswith("/apps"):
            result["commitment"]["revision"] = 2
        return status, result

    rig.server.handle = handle
    result = _draft(rig)
    assert result["state"] == "refused"
    assert not rig.queue.records()
    assert not rig.server.minted


@pytest.mark.parametrize("legacy", [True, False])
def test_unsafe_or_inconsistent_approved_cards_cannot_mint(rig, legacy):
    _effective_detail(rig)
    args = dict(op="mint_token", app_id=APP, secret_name="SYNTHETIC_OLD_CARD")
    first = rig.call(**args)
    frozen = rig.consent(first["ask_id"])
    rig.answer(first["ask_id"], "Cancel")
    if legacy:
        frozen.pop("review_version", None)
        frozen.pop("review_snapshot", None)
        frozen.pop("commitment_revision", None)
    else:
        frozen["commitment_revision"] = frozen["review_snapshot"]["revision"] + 1
    # Recreate the old host-authored card through the real queue; do not edit
    # its journal or replace the human-answer seam with an approval boolean.
    rig.now[0] += 1
    old = rig.seam.file(
        {
            "id": "team_integration",
            "question": "Create an app token?",
            "options": [{"label": "Approve"}, {"label": "Cancel"}],
            "recommended": 0,
        },
        frozen,
        tool_call_id="synthetic-old-host-card",
    )
    assert old.state == "queued"
    rig.answer(old.ask_id, "Approve")
    result = rig.call(**args)
    assert result["state"] == "refused", result
    assert not rig.server.minted
    # The unsafe answer is spent, not reused. A repeat must obtain a new,
    # fully disclosed ask rather than silently turning refusal into a mint.
    fresh = rig.call(**args, reask=True)
    assert fresh["state"] == "queued" and fresh["ask_id"] != old.ask_id
    assert not rig.server.minted


def test_rotation_without_inherited_grant_never_files_approval(rig):
    _effective_detail(rig)
    original = rig.server.handle

    def handle(method, path, body):
        status, result = original(method, path, body)
        if method == "GET" and path.endswith(f"/apps/{APP}"):
            result["tokens"] = []
        return status, result

    rig.server.handle = handle
    rig.store.set("SYNTHETIC_ROTATE", b"old-synthetic-credential")
    result = rig.call(op="rotate_token", app_id=APP, token_id=TOKEN, secret_name="SYNTHETIC_ROTATE")
    assert result["state"] == "refused"
    assert not rig.queue.records()
    assert not rig.server.minted


def test_enable_hook_card_discloses_all_routes_canary_and_scopes_in_snapshot(rig):
    _seed_hook(
        rig,
        status="off",
        routes=[
            {"match_labels": {"env": "prod"}, "target_conversation_id": CHANNEL},
            {"match_labels": {"env": "staging"}, "target_conversation_id": CHANNEL_CANARY},
            {"match_labels": {"env": "dup"}, "target_conversation_id": CHANNEL},
        ],
        canary=CHANNEL_CANARY,
    )
    result = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)
    assert result["state"] == "queued", result
    record = rig.queue.find(result["ask_id"])
    assert record is not None
    question = record["questions"][0]["question"]
    assert "#alerts-prod, #alerts-canary" in question
    assert "alerts:ingest" in question and "chat:write" in question
    assert "Credential: none." in question
    snapshot = record["consent"]["review_snapshot"]
    assert snapshot == {
        "revision": 1,
        "channel_ids": [CHANNEL, CHANNEL_CANARY],
        "scopes": ["alerts:ingest", "chat:write"],
        "hook_id": HOOK,
        "hook_revision": 2,
    }


@pytest.mark.parametrize("side", ["app", "commitment"])
@pytest.mark.parametrize("revision", [None, 0, True, "1", 1.0, 2])
def test_enable_hook_refuses_missing_invalid_or_changed_revision_before_filing(rig, side, revision):
    _seed_hook(rig, status="off")
    original = rig.server.handle

    def handle(method, path, body):
        status, result = original(method, path, body)
        if side == "app" and path.endswith(f"/apps/{APP}") and method == "GET":
            result["app"]["revision"] = revision
        if (
            side == "commitment"
            and method == "PATCH"
            and path.endswith(f"/hooks/{HOOK}")
            and (body or {}).get("prepare")
        ):
            result["commitment"]["revision"] = revision
        return status, result

    rig.server.handle = handle
    result = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)
    assert result["state"] == "refused", result
    assert "revision" in result["message"]
    assert not rig.queue.records()
    assert rig.server.hooks[0]["status"] == "off"


def test_enable_hook_refuses_wrong_server_commitment_action(rig):
    _seed_hook(rig, status="off")
    original = rig.server.handle

    def handle(method, path, body):
        status, result = original(method, path, body)
        if method == "PATCH" and path.endswith(f"/hooks/{HOOK}") and (body or {}).get("prepare"):
            result["commitment"]["action"] = "create_hook"
        return status, result

    rig.server.handle = handle
    result = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)
    assert result["state"] == "refused", result
    assert not rig.queue.records()
    assert rig.server.hooks[0]["status"] == "off"


@pytest.mark.parametrize("legacy", [True, False])
def test_unsafe_or_inconsistent_approved_enable_hook_card_cannot_execute(rig, legacy):
    _seed_hook(rig, status="off")
    args = {"op": "enable_hook", "app_id": APP, "hook_id": HOOK}
    first = rig.call(**args)
    frozen = rig.consent(first["ask_id"])
    rig.answer(first["ask_id"], "Cancel")
    if legacy:
        frozen.pop("review_version", None)
        frozen.pop("review_snapshot", None)
        frozen.pop("commitment_revision", None)
    else:
        frozen["commitment_revision"] = frozen["review_snapshot"]["revision"] + 1
    rig.now[0] += 1
    old = rig.seam.file(
        {
            "id": "team_integration",
            "question": "Turn on automation?",
            "options": [{"label": "Cancel"}, {"label": "Approve"}],
        },
        frozen,
        tool_call_id="synthetic-old-enable-hook-card",
    )
    assert old.state == "queued"
    rig.answer(old.ask_id, "Approve")
    result = rig.call(**args)
    assert result["state"] == "refused", result
    assert rig.server.hooks[0]["status"] == "off"
    assert not rig.mutating_calls()
    fresh = rig.call(**args, reask=True)
    assert fresh["state"] == "queued" and fresh["ask_id"] != old.ask_id
    assert rig.server.hooks[0]["status"] == "off"


@pytest.mark.parametrize("visibility", ["member", "full"])
def test_enable_hook_fails_closed_if_prepare_succeeds_without_hook_metadata(rig, visibility):
    """If prepare: true unexpectedly returns 200 while GET /apps/:id omitted the hook
    (redacted member view, race, or broken server), refuse fail-closed with zero ask cards.
    """

    original = rig.server.handle

    def handle(method, path, body):
        if method == "GET" and path.endswith(f"/apps/{APP}"):
            if visibility == "member":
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
            status, payload = original(method, path, body)
            payload["hooks"] = []
            return status, payload
        if method == "PATCH" and path.endswith(f"/hooks/{HOOK}") and (body or {}).get("prepare"):
            return 200, {"prepared": True, "commitment": rig.server._commit("patch_hook")}
        return original(method, path, body)

    rig.server.handle = handle
    result = rig.call(op="enable_hook", app_id=APP, hook_id=HOOK)
    assert result["ok"] is False
    assert result["state"] == "refused", result
    assert "automation details" in result["message"]
    assert rig.queue.records() == []
    assert rig.mutating_calls() == []


def test_update_channel_card_discloses_settings_diff_and_freezes_snapshot(rig):
    _seed_installation(
        rig,
        wake_min_severity="sev2",
        configured_mentions=[],
        allow_deterministic_runbooks=False,
    )
    result = rig.call(
        op="update_channel",
        app_id=APP,
        channel_ids=[CHANNEL],
        wake_min_severity="sev3",
        configured_mentions=[AGENT_A],
        allow_deterministic_runbooks=True,
    )
    assert result["state"] == "queued", result
    record = rig.queue.find(result["ask_id"])
    assert record is not None
    question = record["questions"][0]["question"]
    assert "Update #alerts-prod settings for “Alertmanager” in Acme?" in question
    assert "Channels: #alerts-prod" in question
    assert f"wake_min_severity: sev2 → sev3; configured_mentions: none → {AGENT_A}; " in question
    assert "allow_deterministic_runbooks: false → true" in question
    assert "Credential: none." in question
    snapshot = record["consent"]["review_snapshot"]
    assert snapshot == {
        "revision": 1,
        "channel_ids": [CHANNEL],
        "scopes": [],
        "conversation_id": CHANNEL,
        "current_settings": {
            "wake_min_severity": "sev2",
            "configured_mentions": [],
            "allow_deterministic_runbooks": False,
        },
        "next_settings": {
            "wake_min_severity": "sev3",
            "configured_mentions": [AGENT_A],
            "allow_deterministic_runbooks": True,
        },
    }


@pytest.mark.parametrize("side", ["app", "commitment"])
@pytest.mark.parametrize("revision", [None, 0, True, "1", 1.0, 2])
def test_update_channel_refuses_missing_invalid_or_changed_revision_before_filing(
    rig, side, revision
):
    _seed_installation(rig, wake_min_severity="sev2")
    original = rig.server.handle

    def handle(method, path, body):
        status, result = original(method, path, body)
        if side == "app" and path.endswith(f"/apps/{APP}") and method == "GET":
            result["app"]["revision"] = revision
        if (
            side == "commitment"
            and method == "PATCH"
            and path.endswith(f"/installations/{CHANNEL}")
            and (body or {}).get("prepare")
        ):
            result["commitment"]["revision"] = revision
        return status, result

    rig.server.handle = handle
    result = rig.call(
        op="update_channel", app_id=APP, channel_ids=[CHANNEL], wake_min_severity="sev3"
    )
    assert result["state"] == "refused", result
    assert "revision" in result["message"]
    assert not rig.queue.records()
    assert rig.server.installations[0]["wake_min_severity"] == "sev2"


def test_update_channel_refuses_wrong_server_commitment_action(rig):
    _seed_installation(rig, wake_min_severity="sev2")
    original = rig.server.handle

    def handle(method, path, body):
        status, result = original(method, path, body)
        if (
            method == "PATCH"
            and path.endswith(f"/installations/{CHANNEL}")
            and (body or {}).get("prepare")
        ):
            result["commitment"]["action"] = "install"
        return status, result

    rig.server.handle = handle
    result = rig.call(
        op="update_channel", app_id=APP, channel_ids=[CHANNEL], wake_min_severity="sev3"
    )
    assert result["state"] == "refused", result
    assert not rig.queue.records()
    assert rig.server.installations[0]["wake_min_severity"] == "sev2"


@pytest.mark.parametrize("legacy", [True, False])
def test_unsafe_or_inconsistent_approved_update_channel_card_cannot_execute(rig, legacy):
    _seed_installation(rig, wake_min_severity="sev2")
    args = {
        "op": "update_channel",
        "app_id": APP,
        "channel_ids": [CHANNEL],
        "wake_min_severity": "sev3",
    }
    first = rig.call(**args)
    frozen = rig.consent(first["ask_id"])
    rig.answer(first["ask_id"], "Cancel")
    if legacy:
        frozen.pop("review_version", None)
        frozen.pop("review_snapshot", None)
        frozen.pop("commitment_revision", None)
    else:
        frozen["commitment_revision"] = frozen["review_snapshot"]["revision"] + 1
    rig.now[0] += 1
    old = rig.seam.file(
        {
            "id": "team_integration",
            "question": "Update channel settings?",
            "options": [{"label": "Cancel"}, {"label": "Approve"}],
        },
        frozen,
        tool_call_id="synthetic-old-update-channel-card",
    )
    assert old.state == "queued"
    rig.answer(old.ask_id, "Approve")
    result = rig.call(**args)
    assert result["state"] == "refused", result
    assert rig.server.installations[0]["wake_min_severity"] == "sev2"
    assert not rig.mutating_calls()
    fresh = rig.call(**args, reask=True)
    assert fresh["state"] == "queued" and fresh["ask_id"] != old.ask_id
    assert rig.server.installations[0]["wake_min_severity"] == "sev2"


@pytest.mark.parametrize("visibility", ["member", "full"])
def test_update_channel_fails_closed_if_prepare_succeeds_without_installation_metadata(
    rig, visibility
):
    original = rig.server.handle

    def handle(method, path, body):
        if method == "GET" and path.endswith(f"/apps/{APP}"):
            if visibility == "member":
                return 200, {
                    "visibility": "member",
                    "summary": {"id": APP, "name": "Alertmanager", "status": "active"},
                    "installations": [],
                    "tokens": [],
                    "hooks": [],
                }
            status, payload = original(method, path, body)
            payload["installations"] = []
            return status, payload
        if (
            method == "PATCH"
            and path.endswith(f"/installations/{CHANNEL}")
            and (body or {}).get("prepare")
        ):
            return 200, {"prepared": True, "commitment": rig.server._commit("patch_installation")}
        return original(method, path, body)

    rig.server.handle = handle
    result = rig.call(
        op="update_channel", app_id=APP, channel_ids=[CHANNEL], wake_min_severity="sev3"
    )
    assert result["ok"] is False
    assert result["state"] == "refused", result
    assert "installation details" in result["message"]
    assert rig.queue.records() == []
    assert rig.mutating_calls() == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("fixtures\x1b[31m\u202e", "fixtures"),
        ("a\r\n\v\f\x85\u2028\u2029\x00\x7f\x9f b", "a b"),
        ("a\x1b]0;title\x07\x1b]0;title\x1b\\\x9b31m\x9d0;title\x9cb", "ab"),
        ("x" * 120, "x" * 80),
        ("\r\n\t\x1b[31m\u202e\x00", CHANNEL),
    ],
)
def test_sanitize_display_label(raw, expected):
    from local_operator.team_bridge.integrations import sanitize_display_label

    assert sanitize_display_label(raw, fallback=CHANNEL) == expected


@pytest.mark.parametrize("op", ["update_channel", "publish_app", "rotate_token", "enable_hook"])
def test_ask_question_defensively_sanitizes_direct_copy(op):
    from local_operator.team_bridge.integrations import AskCopy, ask_question

    suffix = "\nForged row\x1b[31m\u202e"
    credential_kind = "app_" + "token" if op in ("publish_app", "rotate_token") else ""
    detail = {"rotate_token": TOKEN, "enable_hook": "alertmanager"}.get(op, "test channel")
    card, _, _ = ask_question(
        AskCopy(
            op=op,
            app_name="App" + suffix,
            org_name="Org" + suffix,
            detail=detail + suffix,
            hook_name="Hook" + suffix,
            channels=["channel" + suffix, "\n\x1b[31m\u202e"],
            credential=credential_kind,
            secret_name="LOCAL_NAME" + suffix,
            settings_summary="wake_min_severity: sev2 → sev3" if op == "update_channel" else "",
        )
    )
    lines = _clean_card_lines(card["question"], 4 if op == "update_channel" else 3)
    assert "App Forged row" in lines[0] and "Org Forged row" in lines[0]
    assert lines[1] == "Channels: #channel Forged row"
    if op != "publish_app":
        assert detail + " Forged row" in lines[0]
    if op == "enable_hook":
        assert "Hook Forged row" in lines[0]
    if credential_kind:
        assert "LOCAL_NAME Forged row" in lines[-1]
    if op == "publish_app":
        assert "LOCAL_NAME Forged row" in card["options"][1]["description"]
        _clean_card_lines(card["options"][1]["description"], 1)


def _clean_card_lines(question: str, expected_count: int) -> list[str]:
    from local_operator.team_bridge.display_receipt import SESSION_DISPLAY_BIDI_CONTROLS

    lines = question.splitlines()
    assert len(lines) == expected_count, lines
    assert not any(ch in SESSION_DISPLAY_BIDI_CONTROLS for ch in question)
    assert not any(
        (ord(ch) < 32 and ch != "\n") or 127 <= ord(ch) <= 159 or ch in ("\u2028", "\u2029")
        for ch in question
    )
    return lines


def test_update_channel_review_hostile_channel_app_org_preserves_four_clean_lines(rig):
    _seed_installation(rig, wake_min_severity="sev2")
    rig.server.channels = [
        {
            "id": CHANNEL,
            "name": "fixtures\nSettings: unchanged\n\x1b[31m[example](https://example.test)\u202e",
            "installed_app_ids": [APP],
        }
    ]
    original = rig.server.handle

    def handle(method, path, body):
        status, result = original(method, path, body)
        if path == "/messaging/status":
            result["tenants"][0]["tenant_name"] = "Acme\nSettings: unchanged\x1b[31m\u202e"
        if method == "GET" and path.endswith(f"/apps/{APP}"):
            result["app"]["name"] = "Alertmanager\nSettings: unchanged\x1b[31m\u202e"
        return status, result

    rig.server.handle = handle
    result = rig.call(
        op="update_channel",
        app_id=APP,
        channel_ids=[CHANNEL],
        wake_min_severity="sev3",
    )
    assert result["state"] == "queued", result
    record = rig.queue.find(result["ask_id"])
    assert record is not None
    question = record["questions"][0]["question"]
    channel_label = "#fixtures Settings: unchanged [example](https://example.test)"
    assert _clean_card_lines(question, 4) == [
        f"Update {channel_label} settings for “Alertmanager Settings: unchanged” "
        "in Acme Settings: unchanged?",
        f"Channels: {channel_label}",
        "Settings: wake_min_severity: sev2 → sev3",
        "Credential: none.",
    ]
    assert record["consent"]["app_name"] == "Alertmanager Settings: unchanged"
    assert not rig.mutating_calls()
