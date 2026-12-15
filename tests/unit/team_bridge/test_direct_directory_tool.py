"""Directory metadata and direct-message receipts must not imply agent execution.

The local owner fence has independent coverage; keep admission real here so a
read-only directory cannot accidentally make DM a read-shaped mutation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from local_operator.aida import state as aida_state
from local_operator.harness.message_types import BRIDGE_UNTRUSTED_CLAUSE
from local_operator.harness.types import ToolContext
from local_operator.team_bridge import authority as authority_mod
from local_operator.team_bridge import host as host_mod
from local_operator.team_bridge.client import BridgeRefusal
from local_operator.team_bridge.tool import (
    DIRECTORY_MAX,
    BridgeRuntime,
    build_bridge_tool,
    execute_bridge,
)
from tests.unit.team_bridge.test_channel_tool import RecordingClient, _runtime


class DirectoryClient(RecordingClient):
    def __init__(self) -> None:
        super().__init__()
        self.directory_result: dict[str, Any] = {
            "members": [
                {
                    "account_id": "acc_1",
                    "display_label": "Owner",
                    "role": "admin",
                    "bridge_enabled": True,
                    "bridge_state": "active",
                    "agent": {"endpoint_id": "bep_1", "name": "My CoS", "state": "active"},
                },
                {
                    "account_id": "acc_2",
                    "display_label": "Dana",
                    "role": "member",
                    "bridge_enabled": True,
                    "bridge_state": "active",
                    "agent": {"endpoint_id": "bep_2", "name": "Dana's CoS", "state": "active"},
                },
            ]
        }
        self.created_result = {
            "id": "bcv_direct01",
            "kind": "dm",
            "members": [
                {"account_id": "acc_1", "kind": "agent", "endpoint_id": "bep_1", "state": "active"},
                {"account_id": "acc_2", "kind": "agent", "endpoint_id": "bep_2", "state": "active"},
            ],
        }

    async def directory_cached_read(
        self, tenant_id: str, *, expected_account_id: str | None = None, refresh: bool = False
    ) -> tuple[Any, bool]:
        # The tool reads the directory through the client's cache; this fake has
        # no cache, so every read reaches ``directory``, is recorded there, and
        # reports itself as fetched (so a miss is believed without a re-read).
        return await self.directory(tenant_id, expected_account_id=expected_account_id), True

    async def directory(
        self, tenant_id: str, *, expected_account_id: str | None = None
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "method": "directory",
                "tenant_id": tenant_id,
                "expected_account_id": expected_account_id,
            }
        )
        return self.directory_result


@pytest.fixture
def runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> BridgeRuntime:
    # Outbound ops take the relaxed fence (designation excluded); shared reads
    # take the strict one. Both are fenced open here — the fence has its own
    # coverage in test_outbound_session_scope.py / test_h5d_tool.py.
    monkeypatch.setattr(host_mod, "owner_fence_refusal", lambda runtime: None)
    monkeypatch.setattr(host_mod, "outbound_tool_fence", lambda runtime: None)
    # A denied call may schedule admission, but this unit must never start a
    # background status request against a real account or keep a task alive.
    monkeypatch.setattr(host_mod, "admit_soon", lambda runtime: None)
    value = _runtime(DirectoryClient())
    value.config_dir = tmp_path
    value.admission = "admitted"
    return value


def _page(outcome: dict[str, Any]) -> dict[str, Any]:
    assert outcome["ok"] is True
    assert outcome["content"].startswith(BRIDGE_UNTRUSTED_CLAUSE + "\n\n")
    return json.loads(outcome["content"][len(BRIDGE_UNTRUSTED_CLAUSE) + 2 :])


@pytest.mark.asyncio
async def test_directory_is_a_whitelist_not_a_profile_or_body_dump(runtime):
    client = runtime.client
    client.directory_result["body"] = "TOP_LEVEL_BODY_CANARY"
    for member in client.directory_result["members"]:
        member.update(
            body="MEMBER_BODY_CANARY",
            profile={"email": "PROFILE_CANARY", "bio": "BIO_CANARY"},
            avatar_url="https://private.example/AVATAR_CANARY",
            future_field="FUTURE_CANARY",
        )
        member["agent"].update(body="AGENT_BODY_CANARY", profile="AGENT_PROFILE_CANARY")
    outcome = await execute_bridge(runtime, {"op": "directory"})
    expected = [
        {
            "account_id": "acc_1",
            "name": "Owner",
            "role": "admin",
            "bridge_enabled": True,
            "bridge_state": "active",
            "you": True,
            "chief_of_staff": {
                "endpoint_id": "bep_1",
                "name": "My CoS",
                "state": "active",
                "reachable": True,
                "you": True,
            },
        },
        {
            "account_id": "acc_2",
            "name": "Dana",
            "role": "member",
            "bridge_enabled": True,
            "bridge_state": "active",
            "chief_of_staff": {
                "endpoint_id": "bep_2",
                "name": "Dana's CoS",
                "state": "active",
                "reachable": True,
            },
        },
    ]
    assert outcome["members"] == expected
    assert _page(outcome) == {
        "members": expected,
        "count": 2,
        "hub_limit": DIRECTORY_MAX,
        "possibly_truncated": False,
    }
    assert "CANARY" not in json.dumps(outcome)
    assert client.calls == [
        {"method": "directory", "tenant_id": "ten_1", "expected_account_id": "acc_1"}
    ]
    assert list(Path(runtime.config_dir).iterdir()) == []


@pytest.mark.asyncio
async def test_directory_refetches_current_names_and_endpoints(runtime):
    first = await execute_bridge(runtime, {"op": "directory"})
    member = runtime.client.directory_result["members"][1]
    member["display_label"] = "Renamed person"
    member["agent"].update(name="Renamed CoS", endpoint_id="bep_reenrolled")
    second = await execute_bridge(runtime, {"op": "directory"})
    assert first["members"][1]["chief_of_staff"]["name"] == "Dana's CoS"
    assert second["members"][1]["name"] == "Renamed person"
    assert second["members"][1]["chief_of_staff"]["name"] == "Renamed CoS"
    assert second["members"][1]["chief_of_staff"]["endpoint_id"] == "bep_reenrolled"
    assert len(runtime.client.calls) == 2


@pytest.mark.asyncio
async def test_directory_pages_and_caps_the_server_answer(runtime):
    runtime.client.directory_result = {
        "members": [{"account_id": f"acc_{i}"} for i in range(DIRECTORY_MAX + 5)]
    }
    first = await execute_bridge(runtime, {"op": "directory", "limit": 100})
    second = await execute_bridge(
        runtime, {"op": "directory", "limit": 100, "cursor": first["next_cursor"]}
    )
    assert _page(first)["count"] == DIRECTORY_MAX
    assert _page(first)["hub_limit"] == DIRECTORY_MAX
    assert _page(first)["possibly_truncated"] is True
    assert [r["account_id"] for r in first["members"]] == [f"acc_{i}" for i in range(100)]
    assert first["next_cursor"] == "100"
    assert [r["account_id"] for r in second["members"]] == [f"acc_{i}" for i in range(100, 200)]
    assert second["next_cursor"] is None
    empty = await execute_bridge(runtime, {"op": "directory", "cursor": "200"})
    assert empty["members"] == [] and empty["next_cursor"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args", [{"limit": 0}, {"limit": 101}, {"cursor": "-1"}, {"cursor": "oops"}]
)
async def test_bad_directory_bounds_never_fetch(runtime, args):
    result = await execute_bridge(runtime, {"op": "directory", **args})
    assert result["ok"] is False and result["code"] == "invalid_request"
    assert runtime.client.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("address", [{"account_id": "acc_2"}, {"endpoint_id": "bep_2"}])
async def test_dm_resolves_a_current_agent_and_posts_as_runtime_identity(runtime, address):
    result = await execute_bridge(runtime, {"op": "dm", **address, "body": "hello"})
    assert result["ok"] is True
    assert result["destination_type"] == "conversation_dm"
    assert result["conversation_id"] == "bcv_direct01"
    assert result["message_id"] == "bcmsg_post0001" and result["seq"] == 4
    assert result["recipient_state"] == "active"
    assert "Dana's CoS" in result["content"]
    directory, create, post = runtime.client.calls
    assert directory == {
        "method": "directory",
        "tenant_id": "ten_1",
        "expected_account_id": "acc_1",
    }
    assert create == {
        "method": "create_conversation",
        "expected_account_id": "acc_1",
        "body": {
            "tenant_id": "ten_1",
            "kind": "dm",
            "members": [
                {"account_id": "acc_1", "kind": "agent", "endpoint_id": "bep_1"},
                {"account_id": "acc_2", "kind": "agent", "endpoint_id": "bep_2"},
            ],
        },
        "actor_endpoint_id": "bep_1",
        "origin_session_id": "sess_1",
    }
    assert post["conversation_id"] == "bcv_direct01"
    assert post["tenant_id"] == "ten_1" and post["text"] == "hello"
    assert post["actor_endpoint_id"] == "bep_1" and post["origin_session_id"] == "sess_1"
    assert post["client_ref"] and post["thread_root_id"] is None
    assert post["expected_account_id"] == "acc_1"
    # A dm is a WRITE that wakes the other agent like any conversation post, so it
    # legitimately spends the reply guard and records the confirmed outbound body in
    # display_bodies.sqlite3 (source='outbound') for bridge-screen-v10 thread context —
    # the config dir now holds exactly that state and nothing else (no state.sqlite3,
    # no pair-inbox row, no transcript, no session directory). The assertion that used
    # to demand an EMPTY config dir predated the guard and outbound context ring; it is
    # narrowed rather than dropped so the protection it provides is kept (QA round 2).
    # The guard's per-install digest key (reply guard round 1, S-3) is part of that
    # same state.
    assert sorted(p.name for p in Path(runtime.config_dir).iterdir()) == ["team_bridge"]
    assert sorted(p.name for p in (Path(runtime.config_dir) / "team_bridge").iterdir()) == [
        "display_bodies.sqlite3",
        "reply_guard.key",
        "reply_guard.sqlite3",
    ]


@pytest.mark.asyncio
async def test_dm_human_target_does_not_silently_invite_their_agent(runtime):
    """A human target is sent AS a human member, and the real hub's refusal of it
    is answered honestly.

    This fake used to ACCEPT the human-member DM and the test asserted a posted
    body — a success the real hub never gives: agent-server refuses any DM with a
    non-agent member (``400 invalid_request field=members rule=agent_required``,
    ``bridge_conversation_service.go``). The fake now models that refusal, so the
    test pins what an agent actually sees: no silent agent invite, no post, and
    ``dm_human_unsupported`` pointing at a private group instead of ``dm_failed``.
    """

    del runtime.client.directory_result["members"][1]["agent"]
    client = runtime.client

    async def refuse_human_member(body: Any, **kwargs: Any) -> dict[str, Any]:
        client.calls.append({"method": "create_conversation", "body": dict(body), **kwargs})
        if any(member.get("kind") != "agent" for member in body["members"]):
            raise BridgeRefusal(
                "invalid_request",
                "This messaging request is not valid. See details for the field.",
                http_status=400,
                details={"field": "members", "rule": "agent_required"},
            )
        return client.created_result

    client.create_conversation = refuse_human_member
    result = await execute_bridge(
        runtime, {"op": "dm", "account_id": "acc_2", "target": "human", "text": "for Dana"}
    )
    assert result["ok"] is False
    assert result["code"] == "dm_human_unsupported"
    assert "channel_create kind=group" in result["error"]
    assert "Nothing was sent" in result["error"]
    assert client.calls[1]["body"]["members"][1] == {
        "account_id": "acc_2",
        "kind": "human",
    }
    assert [c["method"] for c in client.calls] == ["directory", "create_conversation"]
    assert "recipient_state" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["paused", "disabled"])
async def test_unreachable_agent_never_creates_or_posts(runtime, state):
    runtime.client.directory_result["members"][1]["agent"]["state"] = state
    result = await execute_bridge(runtime, {"op": "dm", "account_id": "acc_2", "body": "hi"})
    assert result["ok"] is False and result["code"] == "not_reachable"
    assert result["reason"] == f"agent_{state}"
    # The fake has no cache, so this read was fetched fresh: the miss is
    # believed without a second read (the warm-cache re-read is pinned by the
    # ``directory_cached_read`` tests below).
    assert [c["method"] for c in runtime.client.calls] == ["directory"]


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["agent", "human"])
async def test_disabled_member_without_agent_never_writes(runtime, target):
    member = runtime.client.directory_result["members"][1]
    member.update(bridge_enabled=False, bridge_state="disabled")
    del member["agent"]
    result = await execute_bridge(
        runtime, {"op": "dm", "account_id": "acc_2", "target": target, "body": "hi"}
    )
    assert result["ok"] is False and result["code"] == "not_reachable"
    assert result["reason"] == ("bridge_disabled" if target == "human" else "no_agent_disabled")
    assert [c["method"] for c in runtime.client.calls] == ["directory"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "address,code,reason",
    [
        ({"account_id": "acc_absent"}, "not_reachable", "not_a_member"),
        ({"endpoint_id": "bep_stale"}, "not_reachable", "unknown_endpoint"),
        ({"account_id": "acc_1"}, "self_target", None),
        ({"account_id": "acc_1", "target": "human"}, "self_target", None),
        ({"endpoint_id": "bep_1"}, "self_target", None),
    ],
)
async def test_unknown_or_self_target_has_no_write(runtime, address, code, reason):
    result = await execute_bridge(runtime, {"op": "dm", **address, "body": "hi"})
    assert result["ok"] is False and result["code"] == code
    assert result.get("reason") == reason
    # One fresh read either way: a miss on a just-fetched copy is not re-read,
    # and a self-target is not about freshness.
    assert [c["method"] for c in runtime.client.calls] == ["directory"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args",
    [
        {"body": "hi"},
        {"account_id": "acc_2", "endpoint_id": "bep_2", "body": "hi"},
        {"account_id": "acc_2", "body": "  "},
        {"account_id": "acc_2", "body": "hi", "thread_root_id": "../../bad"},
        {"account_id": "acc_2", "body": "hi", "actor_endpoint_id": "bep_forged"},
        {"account_id": "acc_2", "body": "hi", "origin_session_id": "forged"},
        {"account_id": "acc_2", "body": "hi", "target": "owner"},
    ],
)
async def test_malformed_dm_or_forged_identity_never_reaches_client(runtime, args):
    result = await execute_bridge(runtime, {"op": "dm", **args})
    assert result["ok"] is False and result["code"] == "invalid_request"
    assert runtime.client.calls == []


@pytest.mark.asyncio
async def test_invited_agent_receipt_says_acceptance_is_needed_before_wake(runtime):
    runtime.client.created_result["members"][1]["state"] = "invited"
    result = await execute_bridge(runtime, {"op": "dm", "account_id": "acc_2", "body": "hi"})
    assert result["ok"] is True and result["state"] == "sent"
    assert result["message_id"] == "bcmsg_post0001" and result["seq"] == 4
    assert result["recipient_state"] == "invited"
    assert "owner must accept before it is woken" in result["content"]
    assert [c["method"] for c in runtime.client.calls] == [
        "directory",
        "create_conversation",
        "conversation_send",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["dm", "shared_conversations", "shared_history"])
async def test_agent_ops_never_fall_back_to_human_identity(runtime, op):
    runtime.owner = _runtime(runtime.client, endpoint_id="").owner
    result = await execute_bridge(runtime, {"op": op})
    assert result["ok"] is False and result["code"] == "no_agent_endpoint"
    assert runtime.client.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state,code", [("paused", "bridge_paused"), ("disabled", "bridge_disabled")]
)
async def test_local_admission_denies_dm_before_directory_or_writes(runtime, state, code):
    runtime.admission = state
    result = await execute_bridge(runtime, {"op": "dm", "account_id": "acc_2", "body": "hi"})
    assert result["ok"] is False and result["code"] == code
    assert runtime.client.calls == []


@pytest.mark.asyncio
async def test_directory_is_readable_while_paused_but_not_disabled(runtime):
    runtime.admission = "paused"
    assert (await execute_bridge(runtime, {"op": "directory"}))["ok"] is True
    runtime.client.calls.clear()
    runtime.admission = "disabled"
    result = await execute_bridge(runtime, {"op": "directory"})
    assert result["ok"] is False and result["code"] == "bridge_disabled"
    assert runtime.client.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["directory", "dm", "shared_conversations", "shared_history"])
async def test_owner_fence_precedes_every_new_operation(runtime, monkeypatch, op):
    def refusal(runtime):
        return {"code": "owner_changed", "error": "owner changed"}

    # Both fences: shared_* keep the strict one, the rest take the outbound one.
    monkeypatch.setattr(host_mod, "owner_fence_refusal", refusal)
    monkeypatch.setattr(host_mod, "outbound_tool_fence", refusal)
    result = await execute_bridge(runtime, {"op": op, "account_id": "acc_2", "body": "hi"})
    assert result["ok"] is False and result["code"] == "owner_changed"
    assert runtime.client.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("op,code", [("directory", "directory_failed"), ("dm", "dm_failed")])
async def test_directory_failure_never_falls_back_to_a_guessed_recipient(runtime, op, code):
    runtime.client.directory = AsyncMock(side_effect=RuntimeError("directory unavailable"))
    result = await execute_bridge(runtime, {"op": op, "account_id": "acc_2", "body": "hi"})
    assert result["ok"] is False and result["code"] == code
    runtime.client.directory.assert_awaited_once_with("ten_1", expected_account_id="acc_1")
    assert runtime.client.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["agent_not_permitted", "member_not_found"])
async def test_hub_refused_recipient_never_posts_even_after_directory_says_active(runtime, code):
    runtime.client.create_conversation = AsyncMock(side_effect=BridgeRefusal(code, "refused"))
    result = await execute_bridge(runtime, {"op": "dm", "account_id": "acc_2", "body": "hi"})
    assert result["ok"] is False and result["code"] == "not_reachable"
    assert result["reason"] == code
    runtime.client.create_conversation.assert_awaited_once()
    assert [c["method"] for c in runtime.client.calls] == ["directory"]


@pytest.mark.asyncio
async def test_opened_dm_with_failed_post_does_not_claim_sent(runtime):
    runtime.client.conversation_send = AsyncMock(side_effect=RuntimeError("transport unavailable"))
    result = await execute_bridge(runtime, {"op": "dm", "account_id": "acc_2", "body": "hi"})
    assert result["ok"] is False and result["code"] == "post_failed"
    assert "bcv_direct01" in result["error"]
    assert "state" not in result and "message_id" not in result
    runtime.client.conversation_send.assert_awaited_once()


@pytest.mark.asyncio
async def test_malformed_opened_dm_id_never_becomes_a_post_path(runtime):
    runtime.client.created_result = {"id": "../../other"}
    result = await execute_bridge(runtime, {"op": "dm", "account_id": "acc_2", "body": "hi"})
    assert result["ok"] is False and result["code"] == "dm_failed"
    assert [c["method"] for c in runtime.client.calls] == ["directory", "create_conversation"]


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["shared_conversations", "shared_history"])
async def test_shared_reads_reject_task_session_even_with_matching_endpoint(
    runtime, monkeypatch, op
):
    monkeypatch.setattr(authority_mod, "authority_fence", lambda runtime: None)
    aida_state.write_state(runtime.config_dir, {"session_id": "different-chief-session"})
    result = await execute_bridge(runtime, {"op": op, "channel_id": "bcv_direct01"})
    assert result["ok"] is False and result["code"] == "not_chief_of_staff"
    assert runtime.client.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["shared_conversations", "shared_history"])
async def test_shared_reads_recheck_authority_even_for_durable_cos(runtime, monkeypatch, op):
    aida_state.write_state(runtime.config_dir, {"session_id": runtime.session_id})
    monkeypatch.setattr(
        authority_mod,
        "authority_fence",
        lambda runtime: {"code": "owner_changed", "error": "owner changed"},
    )
    result = await execute_bridge(runtime, {"op": op, "channel_id": "bcv_direct01"})
    assert result["ok"] is False and result["code"] == "owner_changed"
    assert runtime.client.calls == []


def test_new_ops_publish_read_write_tiers_and_no_actor_override(runtime):
    tool = build_bridge_tool(ToolContext(bridge_runtime=runtime))
    assert tool is not None and tool.call_approval_tier is not None
    for op in ("directory", "shared_conversations", "shared_history"):
        assert tool.call_approval_tier({"op": op}) == "read"
    assert tool.call_approval_tier({"op": "dm"}) == "write"
    props = tool.parameters["properties"]
    assert props["target"]["enum"] == ["agent", "human"]
    assert "account_id" in props and "endpoint_id" in props
    assert "actor_endpoint_id" not in props and "origin_session_id" not in props


@pytest.mark.asyncio
async def test_a_teammate_missing_from_the_cached_directory_is_found_by_one_re_read(runtime):
    """The directory is cached (incident 2026-11-17); a newly joined teammate is
    absent from the cached answer, and the ONE forced re-read finds them."""

    fresh = runtime.client.directory_result
    stale = {"members": [m for m in fresh["members"] if m["account_id"] != "acc_2"]}
    refreshes: list[bool] = []

    async def cached(tenant_id, *, expected_account_id=None, refresh=False):
        # The first answer comes from the cache (not fetched by this call).
        refreshes.append(refresh)
        return (fresh, True) if refresh else (stale, False)

    runtime.client.directory_cached_read = cached
    result = await execute_bridge(runtime, {"op": "dm", "account_id": "acc_2", "body": "hi"})
    assert result["ok"] is True, result
    assert refreshes == [False, True]


@pytest.mark.asyncio
async def test_a_member_absent_after_the_re_read_is_refused_after_one_refresh_only(runtime):
    refreshes: list[bool] = []

    async def cached(tenant_id, *, expected_account_id=None, refresh=False):
        refreshes.append(refresh)
        return runtime.client.directory_result, refresh

    runtime.client.directory_cached_read = cached
    result = await execute_bridge(runtime, {"op": "dm", "account_id": "acc_gone", "body": "hi"})
    assert result["ok"] is False and result["reason"] == "not_a_member"
    assert refreshes == [False, True]


@pytest.mark.asyncio
async def test_a_member_absent_from_a_just_fetched_directory_is_refused_without_a_re_read(
    runtime,
):
    """A cold read is already fresh: its not-a-member answer stands on one read."""

    refreshes: list[bool] = []

    async def cached(tenant_id, *, expected_account_id=None, refresh=False):
        refreshes.append(refresh)
        return runtime.client.directory_result, True

    runtime.client.directory_cached_read = cached
    result = await execute_bridge(runtime, {"op": "dm", "account_id": "acc_gone", "body": "hi"})
    assert result["ok"] is False and result["reason"] == "not_a_member"
    assert refreshes == [False]


@pytest.mark.asyncio
@pytest.mark.parametrize("base", ["https://api.radienthq.com/v1", "https://custom.example/v1"])
@pytest.mark.parametrize("feature", ["missing", None, True, "1", 0, 2, 1])
async def test_session_display_live_feature_wire_types(tmp_path, monkeypatch, base, feature):
    """Hostname and stale positive UI caches cannot enable the optional object."""
    from dataclasses import replace

    import httpx

    from local_operator.team_bridge.client import TeamBridgeClient
    from local_operator.team_bridge.tool import _session_display_send_kwargs
    from tests.unit.team_bridge.test_client import FakeStore, _ok

    monkeypatch.setattr(
        "local_operator.team_bridge.client.org_oauth_destination_allowed", lambda _: True
    )
    monkeypatch.setattr(host_mod, "outbound_tool_fence", lambda _: None)
    calls = []

    def handler(request):
        calls.append(request)
        if request.method == "GET":
            return _ok(
                {
                    "features": (
                        {}
                        if feature == "missing"
                        else {"team_bridge_agent_session_display": feature}
                    )
                }
            )
        return _ok({"id": "bcmsg_display01", "seq": 1}, status=201)

    client = TeamBridgeClient(
        base_url=base, store=FakeStore(), transport=httpx.MockTransport(handler), credential_id=1
    )
    runtime = _runtime(client, config_dir=tmp_path)
    runtime.owner = replace(runtime.owner, canonical_base_url=base)
    # Deliberately seed a positive cache decoy; the direct status route wins.
    from local_operator.team_bridge.client import StatusDiscipline

    monkeypatch.setattr(
        StatusDiscipline,
        "cached_conversation_features",
        lambda self: {"team_bridge_agent_session_display": 1},
    )
    kwargs = await _session_display_send_kwargs(runtime, "Host task")
    await client.conversation_send(
        "bcv_abcd1234",
        client_ref="same-ref",
        text="exact body",
        tenant_id=runtime.tenant_id,
        actor_endpoint_id="bep_1",
        origin_session_id="sess_1",
        **kwargs,
    )
    assert [r.method for r in calls] == ["GET", "POST"]
    body = json.loads(calls[-1].content)
    assert body == {
        "client_ref": "same-ref",
        "body": "exact body",
        "tenant_id": runtime.tenant_id,
        "actor_endpoint_id": "bep_1",
        "origin_session_id": "sess_1",
        **(
            {"agent_session": {"display_label": "Host task"}}
            if type(feature) is int and feature == 1
            else {}
        ),
    }


@pytest.mark.asyncio
async def test_session_display_rollback_and_racy_400_never_strip_retry(tmp_path, monkeypatch):
    import httpx

    from local_operator.team_bridge.client import TeamBridgeClient
    from local_operator.team_bridge.tool import _session_display_send_kwargs
    from tests.unit.team_bridge.test_client import FakeStore, _ok

    monkeypatch.setattr(
        "local_operator.team_bridge.client.org_oauth_destination_allowed", lambda _: True
    )
    monkeypatch.setattr(host_mod, "outbound_tool_fence", lambda _: None)
    bodies = []
    statuses = [1, None, 1, None]

    def handler(request):
        if request.method == "GET":
            value = statuses.pop(0)
            return _ok(
                {"features": {} if value is None else {"team_bridge_agent_session_display": value}}
            )
        body = json.loads(request.content)
        bodies.append(body)
        if len(bodies) == 3:
            return httpx.Response(400, json={"error": "invalid request body"})
        return _ok({"id": "bcmsg_display01", "seq": 1}, status=201)

    client = TeamBridgeClient(
        base_url="https://hub.example",
        store=FakeStore(),
        transport=httpx.MockTransport(handler),
        credential_id=1,
    )
    runtime = _runtime(client, config_dir=tmp_path)
    for index in range(4):
        kwargs = await _session_display_send_kwargs(runtime, "Host task")

        async def send():
            return await client.conversation_send(
                "bcv_abcd1234",
                client_ref=f"ref-{index}",
                text="body",
                actor_endpoint_id="bep_1",
                origin_session_id="sess_1",
                **kwargs,
            )

        if index == 2:
            with pytest.raises(BridgeRefusal) as caught:
                await send()
            assert caught.value.http_status == 400
            assert len(bodies) == 3
        else:
            await send()
    assert ["agent_session" in b for b in bodies] == [True, False, True, False]
    assert [b["client_ref"] for b in bodies] == [f"ref-{i}" for i in range(4)]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["owner", "base", "source", "credential"])
async def test_session_display_discards_late_status_after_source_change(
    tmp_path, monkeypatch, change
):
    from dataclasses import replace

    import httpx

    from local_operator.team_bridge.client import TeamBridgeClient
    from local_operator.team_bridge.tool import _session_display_send_kwargs
    from tests.unit.team_bridge.test_client import FakeStore, _ok

    monkeypatch.setattr(
        "local_operator.team_bridge.client.org_oauth_destination_allowed", lambda _: True
    )
    monkeypatch.setattr(host_mod, "outbound_tool_fence", lambda _: None)
    calls = []

    def handler(request):
        calls.append(request.method)
        if change == "base":
            client._base_url = "https://other.example"
        elif change == "source":
            client._store = FakeStore()
        elif change == "credential":
            client._pinned_credential_id = 2
        else:
            runtime.owner = replace(runtime.owner, enrollment_generation=2)
        return _ok({"features": {"team_bridge_agent_session_display": 1}})

    client = TeamBridgeClient(
        base_url="https://hub.example",
        store=FakeStore(),
        transport=httpx.MockTransport(handler),
        credential_id=1,
    )
    runtime = _runtime(client, config_dir=tmp_path)
    with pytest.raises(BridgeRefusal, match="authority changed"):
        await _session_display_send_kwargs(runtime, "Host task")
    assert calls == ["GET"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 404, 500])
async def test_session_display_status_authority_vs_optional_failure(tmp_path, monkeypatch, status):
    import httpx

    from local_operator.team_bridge.client import TeamBridgeClient
    from local_operator.team_bridge.tool import _session_display_send_kwargs
    from tests.unit.team_bridge.test_client import FakeStore

    monkeypatch.setattr(
        "local_operator.team_bridge.client.org_oauth_destination_allowed", lambda _: True
    )
    monkeypatch.setattr(host_mod, "outbound_tool_fence", lambda _: None)

    def handler(request):
        return httpx.Response(status, json={"error": "denied"})

    client = TeamBridgeClient(
        base_url="https://hub.example",
        store=FakeStore(),
        transport=httpx.MockTransport(handler),
        credential_id=1,
    )
    runtime = _runtime(client, config_dir=tmp_path)
    if status == 500:
        assert "agent_session" not in await _session_display_send_kwargs(runtime, "Host task")
    else:
        with pytest.raises((BridgeRefusal, ValueError)):
            await _session_display_send_kwargs(runtime, "Host task")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"available": False},
        {"api_version": "1", "available": True, "tenants": []},
        {
            "api_version": "1",
            "available": True,
            "tenants": [
                {
                    "tenant_id": "ten_1",
                    "eligible": False,
                    "endpoint": {"id": "bep_1", "state": "active"},
                }
            ],
        },
    ],
)
async def test_session_display_status_definitive_disabled_payload_never_posts(
    tmp_path, monkeypatch, payload
):
    import httpx

    from local_operator.team_bridge.client import TeamBridgeClient
    from local_operator.team_bridge.tool import _session_display_send_kwargs
    from tests.unit.team_bridge.test_client import FakeStore, _ok

    monkeypatch.setattr(
        "local_operator.team_bridge.client.org_oauth_destination_allowed", lambda _: True
    )
    monkeypatch.setattr(host_mod, "outbound_tool_fence", lambda _: None)
    methods = []

    def handler(request):
        methods.append(request.method)
        return _ok({**payload, "features": {"team_bridge_agent_session_display": 1}})

    client = TeamBridgeClient(
        base_url="https://hub.example",
        store=FakeStore(),
        transport=httpx.MockTransport(handler),
        credential_id=1,
    )
    with pytest.raises(BridgeRefusal):
        await _session_display_send_kwargs(_runtime(client, config_dir=tmp_path), "Host task")
    assert methods == ["GET"]


@pytest.mark.asyncio
@pytest.mark.parametrize("display", [None, "", "  ", "Host task"])
@pytest.mark.parametrize("feature", [None, 2])
async def test_unnamed_vs_named_unsupported_probe_preserves_legacy_wire(
    tmp_path, monkeypatch, display, feature
):
    """Only attachable displays acquire probe latency; support is never latched."""
    import httpx

    from local_operator.team_bridge.client import TeamBridgeClient
    from local_operator.team_bridge.tool import _session_display_send_kwargs
    from tests.unit.team_bridge.test_client import FakeStore, _ok

    monkeypatch.setattr(
        "local_operator.team_bridge.client.org_oauth_destination_allowed", lambda _: True
    )
    monkeypatch.setattr(host_mod, "outbound_tool_fence", lambda _: None)
    calls = []

    def handler(request):
        calls.append(request)
        if request.method == "GET":
            assert request.url.path.endswith("/messaging/status")
            return _ok(
                {
                    "features": (
                        {} if feature is None else {"team_bridge_agent_session_display": feature}
                    )
                }
            )
        return _ok({"id": "bcmsg_display01", "seq": 1}, status=201)

    client = TeamBridgeClient(
        base_url="https://hub.example",
        store=FakeStore(),
        transport=httpx.MockTransport(handler),
        credential_id=1,
    )
    runtime = _runtime(client, config_dir=tmp_path)
    # Two independent logical sends prove a prior negative answer cannot turn
    # the next named send into a cached/no-probe send. Unnamed sends add no GET.
    named = bool(display and display.strip())
    for index in range(2):
        start = len(calls)
        kwargs = await _session_display_send_kwargs(runtime, display)
        await client.conversation_send(
            "bcv_abcd1234",
            client_ref=f"logical-{index}",
            text="exact body",
            tenant_id=runtime.tenant_id,
            actor_endpoint_id="bep_1",
            origin_session_id="sess_1",
            **kwargs,
        )
        attempt = calls[start:]
        assert [request.method for request in attempt] == (["GET", "POST"] if named else ["POST"])
        assert json.loads(attempt[-1].content) == {
            "client_ref": f"logical-{index}",
            "body": "exact body",
            "tenant_id": runtime.tenant_id,
            "actor_endpoint_id": "bep_1",
            "origin_session_id": "sess_1",
        }
    assert sum(request.method == "GET" for request in calls) == (2 if named else 0)
